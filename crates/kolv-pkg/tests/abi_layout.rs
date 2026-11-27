use std::collections::BTreeMap;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::JitEngine;
use kolv_hir::lower_source;
use kolv_mir::lower_and_optimize_mir_with_summaries;
use kolv_rt_core::abi_interop::{
    ArrowArray, ArrowArrayStream, ArrowDeviceArray, ArrowSchema, DLDataType, DLDevice,
    DLManagedTensor, DLManagedTensorVersioned, DLPackVersion, DLTensor,
};
use kolv_span::FileId;
use kolv_types::typecheck_hir;

struct ProbeDir(PathBuf);

impl ProbeDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("kolv_abi_probe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create ABI probe temp dir");
        Self(dir)
    }
}

impl Drop for ProbeDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const C_PROBE_SRC: &str = r#"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

struct ArrowDeviceArray {
    struct ArrowArray array;
    int64_t device_id;
    int32_t device_type;
    void* sync_event;
    int64_t reserved[3];
};

struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};

typedef struct { int32_t device_type; int32_t device_id; } DLDevice;
typedef struct { uint8_t code; uint8_t bits; uint16_t lanes; } DLDataType;
typedef struct {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
} DLTensor;
typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;
typedef struct { uint32_t major; uint32_t minor; } DLPackVersion;
typedef struct DLManagedTensorVersioned {
    DLPackVersion version;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensorVersioned* self);
    uint64_t flags;
    DLTensor dl_tensor;
} DLManagedTensorVersioned;

#define EMIT_SZ(T) printf("sizeof_%s=%zu\n", #T, sizeof(T))
#define EMIT_OFF(T, F) printf("offset_%s_%s=%zu\n", #T, #F, offsetof(T, F))

int main(void) {
    EMIT_SZ(struct ArrowSchema);
    EMIT_OFF(struct ArrowSchema, format);
    EMIT_OFF(struct ArrowSchema, flags);
    EMIT_OFF(struct ArrowSchema, n_children);
    EMIT_OFF(struct ArrowSchema, release);
    EMIT_OFF(struct ArrowSchema, private_data);

    EMIT_SZ(struct ArrowArray);
    EMIT_OFF(struct ArrowArray, length);
    EMIT_OFF(struct ArrowArray, null_count);
    EMIT_OFF(struct ArrowArray, offset);
    EMIT_OFF(struct ArrowArray, n_buffers);
    EMIT_OFF(struct ArrowArray, buffers);
    EMIT_OFF(struct ArrowArray, release);
    EMIT_OFF(struct ArrowArray, private_data);

    EMIT_SZ(struct ArrowDeviceArray);
    EMIT_OFF(struct ArrowDeviceArray, device_id);
    EMIT_OFF(struct ArrowDeviceArray, device_type);
    EMIT_OFF(struct ArrowDeviceArray, sync_event);
    EMIT_OFF(struct ArrowDeviceArray, reserved);

    EMIT_SZ(struct ArrowArrayStream);
    EMIT_OFF(struct ArrowArrayStream, get_schema);
    EMIT_OFF(struct ArrowArrayStream, get_next);
    EMIT_OFF(struct ArrowArrayStream, release);

    EMIT_SZ(DLDevice);
    EMIT_OFF(DLDevice, device_id);
    EMIT_SZ(DLDataType);
    EMIT_OFF(DLDataType, bits);
    EMIT_OFF(DLDataType, lanes);
    EMIT_SZ(DLTensor);
    EMIT_OFF(DLTensor, device);
    EMIT_OFF(DLTensor, ndim);
    EMIT_OFF(DLTensor, dtype);
    EMIT_OFF(DLTensor, shape);
    EMIT_OFF(DLTensor, strides);
    EMIT_OFF(DLTensor, byte_offset);
    EMIT_SZ(DLManagedTensor);
    EMIT_OFF(DLManagedTensor, manager_ctx);
    EMIT_OFF(DLManagedTensor, deleter);
    EMIT_SZ(DLPackVersion);
    EMIT_SZ(DLManagedTensorVersioned);
    EMIT_OFF(DLManagedTensorVersioned, manager_ctx);
    EMIT_OFF(DLManagedTensorVersioned, deleter);
    EMIT_OFF(DLManagedTensorVersioned, flags);
    EMIT_OFF(DLManagedTensorVersioned, dl_tensor);
    return 0;
}
"#;

fn run_c_abi_probe() -> BTreeMap<String, usize> {
    let dir = ProbeDir::new();
    let src = dir.0.join("abi_probe.c");
    let bin = dir.0.join("abi_probe");
    fs::write(&src, C_PROBE_SRC).expect("write C probe");

    let cc = Command::new("clang")
        .arg("-std=c99")
        .arg("-Wall")
        .arg("-Werror")
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("invoke clang on C ABI probe");
    assert!(
        cc.status.success(),
        "clang failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let out = Command::new(&bin).output().expect("execute C ABI probe");
    assert!(out.status.success(), "ABI probe exited non-zero");

    let mut map = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_owned(), v.parse::<usize>().expect("parse offset/size"));
        }
    }
    map
}

fn compile_stdlib_jit(rel: &str) -> JitEngine {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    let src = fs::read_to_string(&path).expect("read stdlib ABI module");
    let lowered = lower_source(FileId(600), &src);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);
    let mir = lower_and_optimize_mir_with_summaries(&lowered.module, &[], &types, &safety, &[]);
    JitEngine::compile(&mir).expect("compile stdlib ABI JIT")
}

fn verify_arrow_rust_abi(c: &BTreeMap<String, usize>) {
    assert_eq!(size_of::<ArrowSchema>(), c["sizeof_struct ArrowSchema"]);
    assert_eq!(
        offset_of!(ArrowSchema, format),
        c["offset_struct ArrowSchema_format"]
    );
    assert_eq!(
        offset_of!(ArrowSchema, flags),
        c["offset_struct ArrowSchema_flags"]
    );
    assert_eq!(
        offset_of!(ArrowSchema, n_children),
        c["offset_struct ArrowSchema_n_children"]
    );
    assert_eq!(
        offset_of!(ArrowSchema, release),
        c["offset_struct ArrowSchema_release"]
    );
    assert_eq!(
        offset_of!(ArrowSchema, private_data),
        c["offset_struct ArrowSchema_private_data"]
    );

    assert_eq!(size_of::<ArrowArray>(), c["sizeof_struct ArrowArray"]);
    assert_eq!(
        offset_of!(ArrowArray, length),
        c["offset_struct ArrowArray_length"]
    );
    assert_eq!(
        offset_of!(ArrowArray, null_count),
        c["offset_struct ArrowArray_null_count"]
    );
    assert_eq!(
        offset_of!(ArrowArray, offset),
        c["offset_struct ArrowArray_offset"]
    );
    assert_eq!(
        offset_of!(ArrowArray, n_buffers),
        c["offset_struct ArrowArray_n_buffers"]
    );
    assert_eq!(
        offset_of!(ArrowArray, buffers),
        c["offset_struct ArrowArray_buffers"]
    );
    assert_eq!(
        offset_of!(ArrowArray, release),
        c["offset_struct ArrowArray_release"]
    );
    assert_eq!(
        offset_of!(ArrowArray, private_data),
        c["offset_struct ArrowArray_private_data"]
    );

    assert_eq!(
        size_of::<ArrowDeviceArray>(),
        c["sizeof_struct ArrowDeviceArray"]
    );
    assert_eq!(
        offset_of!(ArrowDeviceArray, device_id),
        c["offset_struct ArrowDeviceArray_device_id"]
    );
    assert_eq!(
        offset_of!(ArrowDeviceArray, device_type),
        c["offset_struct ArrowDeviceArray_device_type"]
    );
    assert_eq!(
        offset_of!(ArrowDeviceArray, sync_event),
        c["offset_struct ArrowDeviceArray_sync_event"]
    );
    assert_eq!(
        offset_of!(ArrowDeviceArray, reserved),
        c["offset_struct ArrowDeviceArray_reserved"]
    );

    assert_eq!(
        size_of::<ArrowArrayStream>(),
        c["sizeof_struct ArrowArrayStream"]
    );
    assert_eq!(
        offset_of!(ArrowArrayStream, get_schema),
        c["offset_struct ArrowArrayStream_get_schema"]
    );
    assert_eq!(
        offset_of!(ArrowArrayStream, get_next),
        c["offset_struct ArrowArrayStream_get_next"]
    );
    assert_eq!(
        offset_of!(ArrowArrayStream, release),
        c["offset_struct ArrowArrayStream_release"]
    );
}

fn verify_dlpack_rust_abi(c: &BTreeMap<String, usize>) {
    assert_eq!(size_of::<DLDevice>(), c["sizeof_DLDevice"]);
    assert_eq!(
        offset_of!(DLDevice, device_id),
        c["offset_DLDevice_device_id"]
    );
    assert_eq!(size_of::<DLDataType>(), c["sizeof_DLDataType"]);
    assert_eq!(offset_of!(DLDataType, bits), c["offset_DLDataType_bits"]);
    assert_eq!(offset_of!(DLDataType, lanes), c["offset_DLDataType_lanes"]);
    assert_eq!(size_of::<DLTensor>(), c["sizeof_DLTensor"]);
    assert_eq!(offset_of!(DLTensor, device), c["offset_DLTensor_device"]);
    assert_eq!(offset_of!(DLTensor, ndim), c["offset_DLTensor_ndim"]);
    assert_eq!(offset_of!(DLTensor, dtype), c["offset_DLTensor_dtype"]);
    assert_eq!(offset_of!(DLTensor, shape), c["offset_DLTensor_shape"]);
    assert_eq!(offset_of!(DLTensor, strides), c["offset_DLTensor_strides"]);
    assert_eq!(
        offset_of!(DLTensor, byte_offset),
        c["offset_DLTensor_byte_offset"]
    );
    assert_eq!(size_of::<DLManagedTensor>(), c["sizeof_DLManagedTensor"]);
    assert_eq!(
        offset_of!(DLManagedTensor, manager_ctx),
        c["offset_DLManagedTensor_manager_ctx"]
    );
    assert_eq!(
        offset_of!(DLManagedTensor, deleter),
        c["offset_DLManagedTensor_deleter"]
    );
    assert_eq!(size_of::<DLPackVersion>(), c["sizeof_DLPackVersion"]);
    assert_eq!(
        size_of::<DLManagedTensorVersioned>(),
        c["sizeof_DLManagedTensorVersioned"]
    );
    assert_eq!(
        offset_of!(DLManagedTensorVersioned, manager_ctx),
        c["offset_DLManagedTensorVersioned_manager_ctx"]
    );
    assert_eq!(
        offset_of!(DLManagedTensorVersioned, deleter),
        c["offset_DLManagedTensorVersioned_deleter"]
    );
    assert_eq!(
        offset_of!(DLManagedTensorVersioned, flags),
        c["offset_DLManagedTensorVersioned_flags"]
    );
    assert_eq!(
        offset_of!(DLManagedTensorVersioned, dl_tensor),
        c["offset_DLManagedTensorVersioned_dl_tensor"]
    );
}

fn verify_arrow_kolv_abi(c: &BTreeMap<String, usize>) {
    let arrow_jit = compile_stdlib_jit("stdlib/arrow_c/arrow_c.kolv");
    let arrow_checks = [
        ("arrow_schema_sizeof", c["sizeof_struct ArrowSchema"]),
        (
            "arrow_schema_offset_format",
            c["offset_struct ArrowSchema_format"],
        ),
        (
            "arrow_schema_offset_flags",
            c["offset_struct ArrowSchema_flags"],
        ),
        (
            "arrow_schema_offset_n_children",
            c["offset_struct ArrowSchema_n_children"],
        ),
        (
            "arrow_schema_offset_release",
            c["offset_struct ArrowSchema_release"],
        ),
        (
            "arrow_schema_offset_private_data",
            c["offset_struct ArrowSchema_private_data"],
        ),
        ("arrow_array_sizeof", c["sizeof_struct ArrowArray"]),
        (
            "arrow_array_offset_length",
            c["offset_struct ArrowArray_length"],
        ),
        (
            "arrow_array_offset_null_count",
            c["offset_struct ArrowArray_null_count"],
        ),
        (
            "arrow_array_offset_offset",
            c["offset_struct ArrowArray_offset"],
        ),
        (
            "arrow_array_offset_n_buffers",
            c["offset_struct ArrowArray_n_buffers"],
        ),
        (
            "arrow_array_offset_buffers",
            c["offset_struct ArrowArray_buffers"],
        ),
        (
            "arrow_array_offset_release",
            c["offset_struct ArrowArray_release"],
        ),
        (
            "arrow_array_offset_private_data",
            c["offset_struct ArrowArray_private_data"],
        ),
        (
            "arrow_device_array_sizeof",
            c["sizeof_struct ArrowDeviceArray"],
        ),
        (
            "arrow_device_array_offset_device_id",
            c["offset_struct ArrowDeviceArray_device_id"],
        ),
        (
            "arrow_device_array_offset_device_type",
            c["offset_struct ArrowDeviceArray_device_type"],
        ),
        (
            "arrow_device_array_offset_sync_event",
            c["offset_struct ArrowDeviceArray_sync_event"],
        ),
        (
            "arrow_device_array_offset_reserved",
            c["offset_struct ArrowDeviceArray_reserved"],
        ),
        (
            "arrow_array_stream_sizeof",
            c["sizeof_struct ArrowArrayStream"],
        ),
        (
            "arrow_array_stream_offset_get_schema",
            c["offset_struct ArrowArrayStream_get_schema"],
        ),
        (
            "arrow_array_stream_offset_get_next",
            c["offset_struct ArrowArrayStream_get_next"],
        ),
        (
            "arrow_array_stream_offset_release",
            c["offset_struct ArrowArrayStream_release"],
        ),
    ];
    for (fn_name, expected) in arrow_checks {
        let got = arrow_jit.call_i64_0(fn_name).expect(fn_name);
        let exp_i64 = i64::try_from(expected).expect("valid Arrow ABI metric");
        assert_eq!(got, exp_i64, "mismatch for {fn_name}");
    }
}

fn verify_dlpack_kolv_abi(c: &BTreeMap<String, usize>) {
    let dlpack_jit = compile_stdlib_jit("stdlib/dlpack/dlpack.kolv");
    let dlpack_checks = [
        ("dlpack_device_sizeof", c["sizeof_DLDevice"]),
        (
            "dlpack_device_offset_device_id",
            c["offset_DLDevice_device_id"],
        ),
        ("dlpack_dtype_sizeof", c["sizeof_DLDataType"]),
        ("dlpack_dtype_offset_bits", c["offset_DLDataType_bits"]),
        ("dlpack_dtype_offset_lanes", c["offset_DLDataType_lanes"]),
        ("dlpack_tensor_sizeof", c["sizeof_DLTensor"]),
        ("dlpack_tensor_offset_device", c["offset_DLTensor_device"]),
        ("dlpack_tensor_offset_ndim", c["offset_DLTensor_ndim"]),
        ("dlpack_tensor_offset_dtype", c["offset_DLTensor_dtype"]),
        ("dlpack_tensor_offset_shape", c["offset_DLTensor_shape"]),
        ("dlpack_tensor_offset_strides", c["offset_DLTensor_strides"]),
        (
            "dlpack_tensor_offset_byte_offset",
            c["offset_DLTensor_byte_offset"],
        ),
        ("dlpack_managed_tensor_sizeof", c["sizeof_DLManagedTensor"]),
        (
            "dlpack_managed_tensor_offset_manager_ctx",
            c["offset_DLManagedTensor_manager_ctx"],
        ),
        (
            "dlpack_managed_tensor_offset_deleter",
            c["offset_DLManagedTensor_deleter"],
        ),
        ("dlpack_version_sizeof", c["sizeof_DLPackVersion"]),
        (
            "dlpack_managed_tensor_versioned_sizeof",
            c["sizeof_DLManagedTensorVersioned"],
        ),
        (
            "dlpack_managed_tensor_versioned_offset_manager_ctx",
            c["offset_DLManagedTensorVersioned_manager_ctx"],
        ),
        (
            "dlpack_managed_tensor_versioned_offset_deleter",
            c["offset_DLManagedTensorVersioned_deleter"],
        ),
        (
            "dlpack_managed_tensor_versioned_offset_flags",
            c["offset_DLManagedTensorVersioned_flags"],
        ),
        (
            "dlpack_managed_tensor_versioned_offset_dl_tensor",
            c["offset_DLManagedTensorVersioned_dl_tensor"],
        ),
    ];
    for (fn_name, expected) in dlpack_checks {
        let got = dlpack_jit.call_i64_0(fn_name).expect(fn_name);
        let exp_i64 = i64::try_from(expected).expect("valid DLPack ABI metric");
        assert_eq!(got, exp_i64, "mismatch for {fn_name}");
    }
}

#[test]
fn arrow_and_dlpack_match_clang_c_abi_and_kolv_stdlib() {
    let c = run_c_abi_probe();
    verify_arrow_rust_abi(&c);
    verify_dlpack_rust_abi(&c);
    verify_arrow_kolv_abi(&c);
    verify_dlpack_kolv_abi(&c);
}
