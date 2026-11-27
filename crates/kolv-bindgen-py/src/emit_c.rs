//! Emits CPython 3.12+ / PEP 703 (`Py_MOD_GIL_NOT_USED`) C-API extension shims with
//! zero-copy `Py_buffer`, Apache Arrow C Data/Device/Stream, and DLPack capsules.

use std::fmt::Write as _;

use kolv_pkg::RuntimeLinkMode;
use kolv_syntax::PassMode;

use crate::inspect::{PyFnSpec, PyModuleSpec, PyParam, PyType, ScalarKind};

/// Generates the full C99 extension shim source code for `spec`.
pub fn emit_cpython_shim(spec: &PyModuleSpec) -> String {
    let mut out = String::with_capacity(16 * 1024);
    emit_c_headers_and_structs(&mut out);
    emit_c_rt_decls_and_deleter(&mut out);
    emit_c_arrow_unwrappers(&mut out);
    emit_c_dlpack_unwrapper(&mut out);
    emit_c_kolv_externs(&mut out, &spec.functions);
    for func in &spec.functions {
        emit_c_fn_wrapper(&mut out, func);
    }
    emit_c_builtin_telemetry(&mut out);
    emit_c_builtin_interop_structs(&mut out);
    emit_c_builtin_interop_getters(&mut out);
    emit_c_builtin_interop_exporters(&mut out);
    emit_c_module_init(&mut out, spec);
    out
}

fn emit_c_headers_and_structs(out: &mut String) {
    out.push_str(
        r"#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#if defined(__GNUC__) || defined(__clang__)
#define KOLV_UNUSED __attribute__((unused))
#else
#define KOLV_UNUSED
#endif

typedef struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
} ArrowSchema;

typedef struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
} ArrowArray;

typedef struct ArrowDeviceArray {
    ArrowArray array;
    int64_t device_id;
    int32_t device_type;
    void *sync_event;
    int64_t reserved[3];
} ArrowDeviceArray;

typedef struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream *, struct ArrowSchema *);
    int (*get_next)(struct ArrowArrayStream *, struct ArrowArray *);
    const char *(*get_last_error)(struct ArrowArrayStream *);
    void (*release)(struct ArrowArrayStream *);
    void *private_data;
} ArrowArrayStream;

typedef struct { int32_t device_type; int32_t device_id; } DLDevice;
typedef struct { uint8_t code; uint8_t bits; uint16_t lanes; } DLDataType;
typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;
typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *);
} DLManagedTensor;

",
    );
}

fn emit_c_rt_decls_and_deleter(out: &mut String) {
    out.push_str(
        r#"typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter deleter, void *deleter_ctx);
extern void kolv_foreign_buf_release(void *buf);
extern void *kolv_cow_alloc(size_t cap, size_t elem_size, size_t elem_align, uint8_t kind);
extern void kolv_cow_free(void *buf, size_t elem_size, size_t elem_align);
extern bool kolv_rc_dec_local(void *hdr);
extern void kolv_free(void *ptr, size_t size, size_t align);
extern size_t kolv_alloc_count(void);
extern size_t kolv_free_count(void);
extern void kolv_reset_alloc_count(void);

static KOLV_UNUSED size_t g_py_deleter_calls = 0;
static KOLV_UNUSED size_t g_last_kernel_allocs = 0;

static KOLV_UNUSED void kolv_py_release_pyobj_deleter(void *ctx, uint8_t *data, size_t len) {
    (void)data;
    (void)len;
    __atomic_fetch_add(&g_py_deleter_calls, 1, __ATOMIC_RELAXED);
    if (ctx != NULL) {
        PyGILState_STATE gstate = PyGILState_Ensure();
        Py_DECREF((PyObject *)ctx);
        PyGILState_Release(gstate);
    }
}

static KOLV_UNUSED PyObject *kolv_py_decode_str(const uint8_t *buf) {
    if (buf == NULL) return PyUnicode_FromString("");
    uint64_t hdr = 0;
    memcpy(&hdr, buf, 8);
    int is_foreign = (int)((hdr >> 56) & 1ULL);
    if (is_foreign) {
        const char *data = NULL;
        size_t len = 0;
        memcpy(&data, buf + 8, 8);
        memcpy(&len, buf + 16, 8);
        return PyUnicode_FromStringAndSize(data ? data : "", (Py_ssize_t)len);
    } else {
        size_t len = 0;
        memcpy(&len, buf + 8, 8);
        return PyUnicode_FromStringAndSize((const char *)(buf + 24), (Py_ssize_t)len);
    }
}

static KOLV_UNUSED void kolv_py_drop_str_buf(uint8_t *buf) {
    if (buf == NULL) return;
    uint64_t hdr = 0;
    memcpy(&hdr, buf, 8);
    uint64_t rc_kind = (hdr >> 62) & 3ULL;
    if (rc_kind == 3ULL) return;
    if ((hdr >> 56) & 1ULL) {
        kolv_foreign_buf_release(buf);
    } else if (kolv_rc_dec_local(buf)) {
        kolv_cow_free(buf, 1, 1);
    }
}

static KOLV_UNUSED void kolv_py_drop_enum_cell(uint8_t *cell) {
    if (cell != NULL && kolv_rc_dec_local(cell)) {
        kolv_free(cell, 24, 8);
    }
}

"#,
    );
}

fn emit_c_arrow_unwrappers(out: &mut String) {
    out.push_str(
        r#"static KOLV_UNUSED int kolv_unwrap_arrow_array(PyObject *obj, ArrowArray **out_arr, PyObject **out_keep) {
    *out_arr = NULL;
    *out_keep = NULL;
    PyObject *cap = NULL;
    if (PyCapsule_CheckExact(obj)) {
        Py_INCREF(obj);
        cap = obj;
        *out_keep = obj;
    } else if (PyObject_HasAttrString(obj, "__arrow_c_array__")) {
        PyObject *tup = PyObject_CallMethod(obj, "__arrow_c_array__", NULL);
        if (!tup) return -1;
        if (!PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) < 2) {
            Py_DECREF(tup);
            PyErr_SetString(PyExc_TypeError, "__arrow_c_array__ must return a 2-tuple");
            return -1;
        }
        cap = PyTuple_GET_ITEM(tup, 1);
        Py_INCREF(cap);
        Py_DECREF(tup);
        *out_keep = cap;
    } else {
        PyErr_SetString(PyExc_TypeError, "expected object supporting __arrow_c_array__ or arrow_array PyCapsule");
        return -1;
    }
    ArrowArray *arr = (ArrowArray *)PyCapsule_GetPointer(cap, "arrow_array");
    if (!arr) {
        Py_CLEAR(*out_keep);
        return -1;
    }
    *out_arr = arr;
    return 0;
}

static KOLV_UNUSED int kolv_unwrap_arrow_device(PyObject *obj, ArrowDeviceArray **out_dev, PyObject **out_keep) {
    *out_dev = NULL;
    *out_keep = NULL;
    PyObject *cap = NULL;
    if (PyCapsule_CheckExact(obj)) {
        Py_INCREF(obj);
        cap = obj;
        *out_keep = obj;
    } else if (PyObject_HasAttrString(obj, "__arrow_c_device_array__")) {
        PyObject *tup = PyObject_CallMethod(obj, "__arrow_c_device_array__", NULL);
        if (!tup) return -1;
        if (!PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) < 2) {
            Py_DECREF(tup);
            PyErr_SetString(PyExc_TypeError, "__arrow_c_device_array__ must return a 2-tuple");
            return -1;
        }
        cap = PyTuple_GET_ITEM(tup, 1);
        Py_INCREF(cap);
        Py_DECREF(tup);
        *out_keep = cap;
    } else {
        PyErr_SetString(PyExc_TypeError, "expected object supporting __arrow_c_device_array__");
        return -1;
    }
    ArrowDeviceArray *dev = (ArrowDeviceArray *)PyCapsule_GetPointer(cap, "arrow_device_array");
    if (!dev) {
        Py_CLEAR(*out_keep);
        return -1;
    }
    *out_dev = dev;
    return 0;
}

static KOLV_UNUSED int kolv_unwrap_arrow_stream(PyObject *obj, ArrowArrayStream **out_stream, PyObject **out_keep) {
    *out_stream = NULL;
    *out_keep = NULL;
    PyObject *cap = NULL;
    if (PyCapsule_CheckExact(obj)) {
        Py_INCREF(obj);
        cap = obj;
        *out_keep = obj;
    } else if (PyObject_HasAttrString(obj, "__arrow_c_stream__")) {
        cap = PyObject_CallMethod(obj, "__arrow_c_stream__", NULL);
        if (!cap) return -1;
        *out_keep = cap;
    } else {
        PyErr_SetString(PyExc_TypeError, "expected object supporting __arrow_c_stream__");
        return -1;
    }
    ArrowArrayStream *stream = (ArrowArrayStream *)PyCapsule_GetPointer(cap, "arrow_array_stream");
    if (!stream) {
        Py_CLEAR(*out_keep);
        return -1;
    }
    *out_stream = stream;
    return 0;
}

"#
    );
}

fn emit_c_dlpack_unwrapper(out: &mut String) {
    out.push_str(
        r#"static KOLV_UNUSED int kolv_unwrap_dlpack(PyObject *obj, DLManagedTensor **out_tensor, size_t *out_elems) {
    *out_tensor = NULL;
    *out_elems = 0;
    PyObject *cap = NULL;
    if (PyCapsule_CheckExact(obj)) {
        Py_INCREF(obj);
        cap = obj;
    } else if (PyObject_HasAttrString(obj, "__dlpack__")) {
        cap = PyObject_CallMethod(obj, "__dlpack__", NULL);
        if (!cap) return -1;
    } else {
        PyErr_SetString(PyExc_TypeError, "expected object supporting __dlpack__ or dltensor PyCapsule");
        return -1;
    }
    DLManagedTensor *managed = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
    if (!managed) {
        Py_DECREF(cap);
        return -1;
    }
    if (PyCapsule_SetName(cap, "used_dltensor") < 0) {
        Py_DECREF(cap);
        return -1;
    }
    PyCapsule_SetDestructor(cap, NULL);
    Py_DECREF(cap);
    size_t elems = 1;
    for (int32_t i = 0; i < managed->dl_tensor.ndim; ++i) {
        int64_t dim = managed->dl_tensor.shape ? managed->dl_tensor.shape[i] : 0;
        if (dim < 0) dim = 0;
        elems *= (size_t)dim;
    }
    if (managed->dl_tensor.ndim == 0 && managed->dl_tensor.data == NULL) {
        elems = 0;
    }
    *out_tensor = managed;
    *out_elems = elems;
    return 0;
}

"#,
    );
}

fn c_abi_param_ty(ty: &PyType) -> &'static str {
    match ty {
        PyType::Scalar(s) => s.c_type(),
        _ => "void *",
    }
}

fn c_abi_ret_ty(ty: &PyType) -> &'static str {
    match ty {
        PyType::Unit => "void",
        PyType::Scalar(s) => s.c_type(),
        _ => "void *",
    }
}

fn emit_c_kolv_externs(out: &mut String, fns: &[PyFnSpec]) {
    for f in fns {
        let ret = c_abi_ret_ty(&f.ret_ty);
        let params: Vec<&'static str> = f.params.iter().map(|p| c_abi_param_ty(&p.ty)).collect();
        let param_list = if params.is_empty() {
            "void".to_owned()
        } else {
            params.join(", ")
        };
        let _ = writeln!(out, "extern {ret} {}({param_list});", f.name);
    }
    out.push('\n');
}

fn emit_c_fn_wrapper(out: &mut String, f: &PyFnSpec) {
    let stream_idx = f
        .params
        .iter()
        .position(|p| matches!(p.ty, PyType::ArrowStream(_)));
    let _ = writeln!(
        out,
        "static PyObject *pywrap_{}(PyObject *self, PyObject *args) {{",
        f.name
    );
    let _ = writeln!(out, "    (void)self;");
    let _ = writeln!(
        out,
        "    if (PyTuple_GET_SIZE(args) != {}) {{\n        PyErr_Format(PyExc_TypeError, \"{}() takes exactly {} arguments (got %zd)\", PyTuple_GET_SIZE(args));\n        return NULL;\n    }}",
        f.params.len(),
        f.name,
        f.params.len()
    );
    let _ = writeln!(out, "    PyObject *ret_obj = NULL;");

    for (idx, p) in f.params.iter().enumerate() {
        emit_param_cleanup_decls(out, idx, p);
    }
    for (idx, p) in f.params.iter().enumerate() {
        emit_param_marshal(out, idx, p);
    }

    if let Some(sidx) = stream_idx {
        emit_stream_call_block(out, f, sidx);
    } else {
        emit_direct_call_block(out, f);
    }

    let _ = writeln!(out, "cleanup:");
    for (idx, p) in f.params.iter().enumerate().rev() {
        emit_param_cleanup(out, idx, p);
    }
    let _ = writeln!(out, "    return ret_obj;");
    let _ = writeln!(out, "}}\n");
}

fn emit_param_cleanup_decls(out: &mut String, idx: usize, p: &PyParam) {
    match &p.ty {
        PyType::Scalar(s) => {
            let _ = writeln!(out, "    {} arg_{idx} = 0;", s.c_type());
        }
        PyType::Vec(_) => {
            let _ = writeln!(out, "    uint8_t *arg_{idx} = NULL;");
        }
        PyType::Slice(_) => {
            let _ = writeln!(
                out,
                "    Py_buffer buf_{idx} = {{0}}; int has_buf_{idx} = 0; void *arg_{idx} = NULL;"
            );
        }
        PyType::ArrowArrayView(_) => {
            let _ = writeln!(
                out,
                "    ArrowArray *arr_{idx} = NULL; PyObject *keep_{idx} = NULL; void *arg_{idx} = NULL;"
            );
        }
        PyType::ArrowDeviceArray(_) => {
            let _ = writeln!(
                out,
                "    ArrowDeviceArray *dev_{idx} = NULL; PyObject *keep_{idx} = NULL; void *arg_{idx} = NULL;"
            );
        }
        PyType::ArrowStream(_) => {
            let _ = writeln!(
                out,
                "    ArrowArrayStream *stream_{idx} = NULL; PyObject *keep_{idx} = NULL; void *arg_{idx} = NULL;"
            );
        }
        PyType::DlPackTensor(_) => {
            let _ = writeln!(
                out,
                "    DLManagedTensor *dlm_{idx} = NULL; size_t dl_elems_{idx} = 0; void *arg_{idx} = NULL;"
            );
        }
        _ => {
            let _ = writeln!(out, "    void *arg_{idx} = NULL;");
        }
    }
}

fn emit_param_marshal(out: &mut String, idx: usize, p: &PyParam) {
    let _ = writeln!(out, "    {{ PyObject *o = PyTuple_GET_ITEM(args, {idx});");
    match &p.ty {
        PyType::Scalar(ScalarKind::Int | ScalarKind::I64 | ScalarKind::I32 | ScalarKind::U8) => {
            let _ = writeln!(
                out,
                "        long long v = PyLong_AsLongLong(o); if (v == -1 && PyErr_Occurred()) goto cleanup; arg_{idx} = ({})v;",
                c_abi_param_ty(&p.ty)
            );
        }
        PyType::Scalar(ScalarKind::F64 | ScalarKind::F32) => {
            let _ = writeln!(
                out,
                "        double v = PyFloat_AsDouble(o); if (v == -1.0 && PyErr_Occurred()) goto cleanup; arg_{idx} = ({})v;",
                c_abi_param_ty(&p.ty)
            );
        }
        PyType::Scalar(ScalarKind::Bool) => {
            let _ = writeln!(
                out,
                "        int truth = PyObject_IsTrue(o); if (truth < 0) goto cleanup; arg_{idx} = (int64_t)(truth != 0);"
            );
        }
        PyType::Str => {
            let _ = writeln!(
                out,
                "        Py_ssize_t slen = 0; const char *utf8 = PyUnicode_AsUTF8AndSize(o, &slen); if (!utf8) goto cleanup;\n        Py_INCREF(o);\n        arg_{idx} = kolv_foreign_buf_new((uint8_t *)utf8, (size_t)slen, kolv_py_release_pyobj_deleter, (void *)o);\n        if (!arg_{idx}) {{ Py_DECREF(o); PyErr_NoMemory(); goto cleanup; }}"
            );
        }
        PyType::Vec(_) => {
            let _ = writeln!(
                out,
                "        if (!PyList_Check(o)) {{ PyErr_SetString(PyExc_TypeError, \"expected Python list for Vec[T]\"); goto cleanup; }}\n        Py_ssize_t n = PyList_GET_SIZE(o);\n        size_t cap = (size_t)(n > 4 ? n : 4);\n        arg_{idx} = (uint8_t *)kolv_cow_alloc(cap, 8, 8, 0);\n        if (!arg_{idx}) {{ PyErr_NoMemory(); goto cleanup; }}\n        size_t n_sz = (size_t)n;\n        memcpy(arg_{idx} + 8, &n_sz, 8);\n        for (Py_ssize_t k = 0; k < n; ++k) {{\n            long long item = PyLong_AsLongLong(PyList_GET_ITEM(o, k));\n            if (item == -1 && PyErr_Occurred()) goto cleanup;\n            int64_t v64 = (int64_t)item;\n            memcpy(arg_{idx} + 24 + (size_t)k * 8, &v64, 8);\n        }}"
            );
        }
        PyType::Slice(s) => {
            let flags = if matches!(p.mode, PassMode::Inout) {
                "PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS"
            } else {
                "PyBUF_C_CONTIGUOUS"
            };
            let esz = s.byte_size();
            let _ = writeln!(
                out,
                "        if (PyObject_GetBuffer(o, &buf_{idx}, {flags}) != 0) goto cleanup;\n        has_buf_{idx} = 1;\n        if (buf_{idx}.itemsize != {esz} && buf_{idx}.len > 0 && (buf_{idx}.len % {esz}) != 0) {{ PyErr_SetString(PyExc_ValueError, \"buffer element stride mismatch\"); goto cleanup; }}\n        arg_{idx} = kolv_foreign_buf_new((uint8_t *)buf_{idx}.buf, (size_t)buf_{idx}.len / {esz}, NULL, NULL);\n        if (!arg_{idx}) {{ PyErr_NoMemory(); goto cleanup; }}"
            );
        }
        PyType::ArrowArrayView(s) => {
            let esz = s.byte_size();
            let _ = writeln!(
                out,
                "        if (kolv_unwrap_arrow_array(o, &arr_{idx}, &keep_{idx}) != 0) goto cleanup;\n        if (arr_{idx}->n_buffers < 2 || (!arr_{idx}->buffers[1] && arr_{idx}->length > 0)) {{ PyErr_SetString(PyExc_ValueError, \"ArrowArray missing data buffer[1]\"); goto cleanup; }}\n        uint8_t *base_p = arr_{idx}->buffers[1] ? (uint8_t *)arr_{idx}->buffers[1] + (size_t)arr_{idx}->offset * {esz} : NULL;\n        arg_{idx} = kolv_foreign_buf_new(base_p, (size_t)arr_{idx}->length, NULL, NULL);\n        if (!arg_{idx}) {{ PyErr_NoMemory(); goto cleanup; }}"
            );
        }
        PyType::ArrowDeviceArray(s) => {
            let esz = s.byte_size();
            let _ = writeln!(
                out,
                "        if (kolv_unwrap_arrow_device(o, &dev_{idx}, &keep_{idx}) != 0) goto cleanup;\n        if (dev_{idx}->device_type != 1) {{ PyErr_Format(PyExc_ValueError, \"CPU kernel received non-CPU ArrowDeviceArray (device_type=%d)\", dev_{idx}->device_type); goto cleanup; }}\n        if (dev_{idx}->array.n_buffers < 2 || (!dev_{idx}->array.buffers[1] && dev_{idx}->array.length > 0)) {{ PyErr_SetString(PyExc_ValueError, \"ArrowDeviceArray missing data buffer[1]\"); goto cleanup; }}\n        uint8_t *base_p = dev_{idx}->array.buffers[1] ? (uint8_t *)dev_{idx}->array.buffers[1] + (size_t)dev_{idx}->array.offset * {esz} : NULL;\n        arg_{idx} = kolv_foreign_buf_new(base_p, (size_t)dev_{idx}->array.length, NULL, NULL);\n        if (!arg_{idx}) {{ PyErr_NoMemory(); goto cleanup; }}"
            );
        }
        PyType::ArrowStream(_) => {
            let _ = writeln!(
                out,
                "        if (kolv_unwrap_arrow_stream(o, &stream_{idx}, &keep_{idx}) != 0) goto cleanup;"
            );
        }
        PyType::DlPackTensor(s) => {
            let (code, bits) = s.dlpack_code_bits();
            let _ = writeln!(
                out,
                "        if (kolv_unwrap_dlpack(o, &dlm_{idx}, &dl_elems_{idx}) != 0) goto cleanup;\n        if (dlm_{idx}->dl_tensor.device.device_type != 1) {{ PyErr_Format(PyExc_ValueError, \"CPU kernel received non-CPU DLPack tensor (device_type=%d)\", dlm_{idx}->dl_tensor.device.device_type); goto cleanup; }}\n        if (dlm_{idx}->dl_tensor.dtype.code != {code} || dlm_{idx}->dl_tensor.dtype.bits != {bits}) {{ PyErr_Format(PyExc_TypeError, \"DLPack dtype mismatch (got code=%u bits=%u, expected code={code} bits={bits})\", dlm_{idx}->dl_tensor.dtype.code, dlm_{idx}->dl_tensor.dtype.bits); goto cleanup; }}\n        uint8_t *base_p = dlm_{idx}->dl_tensor.data ? (uint8_t *)dlm_{idx}->dl_tensor.data + (size_t)dlm_{idx}->dl_tensor.byte_offset : NULL;\n        arg_{idx} = kolv_foreign_buf_new(base_p, dl_elems_{idx}, NULL, NULL);\n        if (!arg_{idx}) {{ PyErr_NoMemory(); goto cleanup; }}"
            );
        }
        _ => {
            let _ = writeln!(out, "        (void)o;");
        }
    }
    let _ = writeln!(out, "    }}");
}

fn emit_direct_call_block(out: &mut String, f: &PyFnSpec) {
    let args: Vec<String> = (0..f.params.len()).map(|i| format!("arg_{i}")).collect();
    let call_expr = format!("{}({})", f.name, args.join(", "));
    let _ = writeln!(out, "    size_t allocs_before = kolv_alloc_count();");
    let ret = c_abi_ret_ty(&f.ret_ty);
    if f.ret_ty == PyType::Unit {
        let _ = writeln!(
            out,
            "    Py_BEGIN_ALLOW_THREADS\n    {call_expr};\n    Py_END_ALLOW_THREADS\n    size_t allocs_after = kolv_alloc_count();\n    __atomic_store_n(&g_last_kernel_allocs, allocs_after - allocs_before, __ATOMIC_RELAXED);\n    Py_INCREF(Py_None);\n    ret_obj = Py_None;"
        );
    } else {
        let _ = writeln!(
            out,
            "    {ret} raw_res;\n    Py_BEGIN_ALLOW_THREADS\n    raw_res = {call_expr};\n    Py_END_ALLOW_THREADS\n    size_t allocs_after = kolv_alloc_count();\n    __atomic_store_n(&g_last_kernel_allocs, allocs_after - allocs_before, __ATOMIC_RELAXED);"
        );
        emit_return_conversion(out, &f.ret_ty, "raw_res");
    }
}

fn emit_stream_call_block(out: &mut String, f: &PyFnSpec, sidx: usize) {
    let esz = match &f.params[sidx].ty {
        PyType::ArrowStream(s) => s.byte_size(),
        _ => 8,
    };
    let args: Vec<String> = (0..f.params.len()).map(|i| format!("arg_{i}")).collect();
    let call_expr = format!("{}({})", f.name, args.join(", "));
    let (acc_decl, acc_expr, ret_conv) = match f.ret_ty {
        PyType::Scalar(ScalarKind::F64 | ScalarKind::F32) => (
            "double total_acc = 0.0;",
            "total_acc += (double)batch_res;",
            "ret_obj = PyFloat_FromDouble(total_acc);",
        ),
        PyType::Scalar(_) => (
            "int64_t total_acc = 0;",
            "total_acc += (int64_t)batch_res;",
            "ret_obj = PyLong_FromLongLong((long long)total_acc);",
        ),
        _ => ("", "", "Py_INCREF(Py_None); ret_obj = Py_None;"),
    };
    let ret = c_abi_ret_ty(&f.ret_ty);
    let _ = writeln!(out, "    {acc_decl}");
    let _ = writeln!(
        out,
        "    size_t total_kernel_allocs = 0;\n    while (stream_{sidx}->get_next != NULL) {{\n        ArrowArray batch = {{0}};\n        int rc = stream_{sidx}->get_next(stream_{sidx}, &batch);\n        if (rc != 0) {{ PyErr_Format(PyExc_RuntimeError, \"Arrow stream get_next failed (rc=%d)\", rc); goto cleanup; }}\n        if (!batch.release) break;\n        uint8_t *bp = (batch.n_buffers >= 2 && batch.buffers[1]) ? (uint8_t *)batch.buffers[1] + (size_t)batch.offset * {esz} : NULL;\n        arg_{sidx} = kolv_foreign_buf_new(bp, (size_t)batch.length, NULL, NULL);\n        if (!arg_{sidx}) {{ batch.release(&batch); PyErr_NoMemory(); goto cleanup; }}\n        size_t b_before = kolv_alloc_count();"
    );
    if f.ret_ty == PyType::Unit {
        let _ = writeln!(
            out,
            "        Py_BEGIN_ALLOW_THREADS\n        {call_expr};\n        Py_END_ALLOW_THREADS"
        );
    } else {
        let _ = writeln!(
            out,
            "        {ret} batch_res;\n        Py_BEGIN_ALLOW_THREADS\n        batch_res = {call_expr};\n        Py_END_ALLOW_THREADS\n        {acc_expr}"
        );
    }
    let _ = writeln!(
        out,
        "        size_t b_after = kolv_alloc_count();\n        total_kernel_allocs += (b_after - b_before);\n        kolv_foreign_buf_release(arg_{sidx});\n        arg_{sidx} = NULL;\n        if (batch.release) batch.release(&batch);\n    }}\n    __atomic_store_n(&g_last_kernel_allocs, total_kernel_allocs, __ATOMIC_RELAXED);\n    {ret_conv}"
    );
}

fn emit_return_conversion(out: &mut String, ty: &PyType, var: &str) {
    match ty {
        PyType::Scalar(ScalarKind::Bool) => {
            let _ = writeln!(out, "    ret_obj = PyBool_FromLong((long)({var} != 0));");
        }
        PyType::Scalar(ScalarKind::F64 | ScalarKind::F32) => {
            let _ = writeln!(out, "    ret_obj = PyFloat_FromDouble((double){var});");
        }
        PyType::Scalar(_) => {
            let _ = writeln!(out, "    ret_obj = PyLong_FromLongLong((long long){var});");
        }
        PyType::Str => {
            let _ = writeln!(
                out,
                "    ret_obj = kolv_py_decode_str((const uint8_t *){var});\n    kolv_py_drop_str_buf((uint8_t *){var});"
            );
        }
        PyType::Option(inner) => {
            let _ = writeln!(
                out,
                "    uint8_t *cell = (uint8_t *){var};\n    int64_t tag = 1;\n    if (cell) memcpy(&tag, cell + 8, 8);\n    if (tag == 0) {{\n        {}",
                decode_payload_slot(inner, "cell + 16", "ret_obj")
            );
            let _ = writeln!(
                out,
                "    }} else {{\n        Py_INCREF(Py_None);\n        ret_obj = Py_None;\n    }}\n    kolv_py_drop_enum_cell(cell);"
            );
        }
        PyType::Result(ok, err) => {
            let _ = writeln!(
                out,
                "    uint8_t *cell = (uint8_t *){var};\n    int64_t tag = 1;\n    if (cell) memcpy(&tag, cell + 8, 8);\n    if (tag == 0) {{\n        {}\n    }} else {{\n        {}\n    }}\n    kolv_py_drop_enum_cell(cell);",
                decode_payload_slot(ok, "cell + 16", "ret_obj"),
                emit_err_raise(err, "cell + 16"),
            );
        }
        _ => {
            let _ = writeln!(
                out,
                "    (void){var}; Py_INCREF(Py_None); ret_obj = Py_None;"
            );
        }
    }
}

fn decode_payload_slot(ty: &PyType, ptr_expr: &str, dst: &str) -> String {
    match ty {
        PyType::Scalar(ScalarKind::F64 | ScalarKind::F32) => {
            format!("double pv = 0.0; memcpy(&pv, {ptr_expr}, 8); {dst} = PyFloat_FromDouble(pv);")
        }
        PyType::Scalar(ScalarKind::Bool) => {
            format!(
                "int64_t pv = 0; memcpy(&pv, {ptr_expr}, 8); {dst} = PyBool_FromLong((long)(pv != 0));"
            )
        }
        PyType::Scalar(_) => {
            format!(
                "int64_t pv = 0; memcpy(&pv, {ptr_expr}, 8); {dst} = PyLong_FromLongLong((long long)pv);"
            )
        }
        PyType::Str => format!(
            "uint8_t *sptr = NULL; memcpy(&sptr, {ptr_expr}, 8); {dst} = kolv_py_decode_str(sptr); kolv_py_drop_str_buf(sptr);"
        ),
        _ => format!("Py_INCREF(Py_None); {dst} = Py_None;"),
    }
}

fn emit_err_raise(ty: &PyType, ptr_expr: &str) -> String {
    match ty {
        PyType::Str => format!(
            "uint8_t *eptr = NULL; memcpy(&eptr, {ptr_expr}, 8); PyObject *eo = kolv_py_decode_str(eptr); kolv_py_drop_str_buf(eptr); if (eo) {{ PyErr_SetObject(PyExc_ValueError, eo); Py_DECREF(eo); }} else PyErr_SetString(PyExc_ValueError, \"Kolv Err\");"
        ),
        _ => format!(
            "int64_t code = 0; memcpy(&code, {ptr_expr}, 8); PyErr_Format(PyExc_ValueError, \"Kolv Err(%lld)\", (long long)code);"
        ),
    }
}

fn emit_param_cleanup(out: &mut String, idx: usize, p: &PyParam) {
    match &p.ty {
        PyType::Str | PyType::ArrowArrayView(_) | PyType::ArrowDeviceArray(_) => {
            let _ = writeln!(
                out,
                "    if (arg_{idx}) kolv_foreign_buf_release(arg_{idx});"
            );
            if matches!(
                p.ty,
                PyType::ArrowArrayView(_) | PyType::ArrowDeviceArray(_)
            ) {
                let _ = writeln!(out, "    Py_XDECREF(keep_{idx});");
            }
        }
        PyType::Vec(_) => {
            let _ = writeln!(
                out,
                "    if (arg_{idx} && kolv_rc_dec_local(arg_{idx})) kolv_cow_free(arg_{idx}, 8, 8);"
            );
        }
        PyType::Slice(_) => {
            let _ = writeln!(
                out,
                "    if (arg_{idx}) kolv_foreign_buf_release(arg_{idx});\n    if (has_buf_{idx}) PyBuffer_Release(&buf_{idx});"
            );
        }
        PyType::ArrowStream(_) => {
            let _ = writeln!(
                out,
                "    if (arg_{idx}) kolv_foreign_buf_release(arg_{idx});\n    if (stream_{idx} && stream_{idx}->release) stream_{idx}->release(stream_{idx});\n    Py_XDECREF(keep_{idx});"
            );
        }
        PyType::DlPackTensor(_) => {
            let _ = writeln!(
                out,
                "    if (arg_{idx}) kolv_foreign_buf_release(arg_{idx});\n    if (dlm_{idx} && dlm_{idx}->deleter) dlm_{idx}->deleter(dlm_{idx});"
            );
        }
        _ => {}
    }
}

fn emit_c_builtin_telemetry(out: &mut String) {
    out.push_str(
        r"static PyObject *py_kolv_alloc_count(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    return PyLong_FromUnsignedLongLong((unsigned long long)kolv_alloc_count());
}
static PyObject *py_kolv_free_count(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    return PyLong_FromUnsignedLongLong((unsigned long long)kolv_free_count());
}
static PyObject *py_kolv_live_allocs(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    size_t a = kolv_alloc_count();
    size_t f = kolv_free_count();
    return PyLong_FromUnsignedLongLong((unsigned long long)(a >= f ? a - f : 0));
}
static PyObject *py_kolv_last_kernel_allocs(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    size_t v = __atomic_load_n(&g_last_kernel_allocs, __ATOMIC_RELAXED);
    return PyLong_FromUnsignedLongLong((unsigned long long)v);
}
static PyObject *py_kolv_reset_alloc_count(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    kolv_reset_alloc_count();
    __atomic_store_n(&g_last_kernel_allocs, 0, __ATOMIC_RELAXED);
    Py_RETURN_NONE;
}
static PyObject *py_kolv_deleter_call_count(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    size_t c = __atomic_load_n(&g_py_deleter_calls, __ATOMIC_RELAXED);
    return PyLong_FromUnsignedLongLong((unsigned long long)c);
}

",
    );
}

fn emit_c_builtin_interop_structs(out: &mut String) {
    out.push_str(
        r#"typedef struct {
    ArrowArray array;
    Py_buffer view;
    const void *buffers[2];
} KolvPyArrowExport;

typedef struct {
    ArrowDeviceArray dev;
    Py_buffer view;
    const void *buffers[2];
} KolvPyArrowDeviceExport;

typedef struct {
    DLManagedTensor managed;
    Py_buffer view;
    int64_t shape[1];
    int64_t strides[1];
} KolvPyDlPackExport;

static void kolv_release_arrow_export(ArrowArray *arr) {
    if (!arr || !arr->private_data) return;
    KolvPyArrowExport *ex = (KolvPyArrowExport *)arr->private_data;
    arr->release = NULL;
    __atomic_fetch_add(&g_py_deleter_calls, 1, __ATOMIC_RELAXED);
    PyGILState_STATE gs = PyGILState_Ensure();
    PyBuffer_Release(&ex->view);
    PyGILState_Release(gs);
    free(ex);
}

static void kolv_arrow_capsule_destructor(PyObject *cap) {
    ArrowArray *arr = (ArrowArray *)PyCapsule_GetPointer(cap, "arrow_array");
    if (arr && arr->release) arr->release(arr);
}

static void kolv_release_arrow_device_export(ArrowArray *arr) {
    if (!arr || !arr->private_data) return;
    KolvPyArrowDeviceExport *ex = (KolvPyArrowDeviceExport *)arr->private_data;
    arr->release = NULL;
    __atomic_fetch_add(&g_py_deleter_calls, 1, __ATOMIC_RELAXED);
    PyGILState_STATE gs = PyGILState_Ensure();
    PyBuffer_Release(&ex->view);
    PyGILState_Release(gs);
    free(ex);
}

static void kolv_arrow_device_capsule_destructor(PyObject *cap) {
    ArrowDeviceArray *dev = (ArrowDeviceArray *)PyCapsule_GetPointer(cap, "arrow_device_array");
    if (dev && dev->array.release) dev->array.release(&dev->array);
}

static void kolv_release_dlpack_export(DLManagedTensor *self) {
    if (!self) return;
    KolvPyDlPackExport *ex = (KolvPyDlPackExport *)self->manager_ctx;
    __atomic_fetch_add(&g_py_deleter_calls, 1, __ATOMIC_RELAXED);
    PyGILState_STATE gs = PyGILState_Ensure();
    PyBuffer_Release(&ex->view);
    PyGILState_Release(gs);
    free(ex);
}

static void kolv_dlpack_capsule_destructor(PyObject *cap) {
    if (!PyCapsule_IsValid(cap, "dltensor")) return;
    DLManagedTensor *m = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
    if (m && m->deleter) m->deleter(m);
}

"#,
    );
}

fn emit_c_builtin_interop_getters(out: &mut String) {
    out.push_str(
        r#"static PyObject *py_kolv_buffer_ptr(PyObject *self, PyObject *arg) {
    (void)self;
    Py_buffer view = {0};
    if (PyObject_GetBuffer(arg, &view, PyBUF_C_CONTIGUOUS) != 0) return NULL;
    unsigned long long addr = (unsigned long long)(uintptr_t)view.buf;
    PyBuffer_Release(&view);
    return PyLong_FromUnsignedLongLong(addr);
}

static PyObject *py_kolv_arrow_data_ptr(PyObject *self, PyObject *arg) {
    (void)self;
    ArrowArray *arr = NULL; PyObject *keep = NULL;
    if (kolv_unwrap_arrow_array(arg, &arr, &keep) != 0) return NULL;
    const void *ptr = (arr->n_buffers >= 2 && arr->buffers) ? arr->buffers[1] : NULL;
    unsigned long long addr = ptr ? (unsigned long long)((uintptr_t)ptr + (uintptr_t)(arr->offset * 8)) : 0ULL;
    Py_XDECREF(keep);
    return PyLong_FromUnsignedLongLong(addr);
}

static PyObject *py_kolv_arrow_device_info(PyObject *self, PyObject *arg) {
    (void)self;
    ArrowDeviceArray *dev = NULL; PyObject *keep = NULL;
    if (kolv_unwrap_arrow_device(arg, &dev, &keep) != 0) return NULL;
    const void *ptr = (dev->array.n_buffers >= 2 && dev->array.buffers) ? dev->array.buffers[1] : NULL;
    unsigned long long addr = ptr ? (unsigned long long)((uintptr_t)ptr + (uintptr_t)(dev->array.offset * 8)) : 0ULL;
    PyObject *out = Py_BuildValue("(iLKL)", (int)dev->device_type, (long long)dev->device_id, addr, (long)dev->array.length);
    Py_XDECREF(keep);
    return out;
}

static PyObject *py_kolv_dlpack_info(PyObject *self, PyObject *arg) {
    (void)self;
    DLManagedTensor *m = NULL; size_t elems = 0;
    if (kolv_unwrap_dlpack(arg, &m, &elems) != 0) return NULL;
    unsigned long long addr = m->dl_tensor.data ? (unsigned long long)((uintptr_t)m->dl_tensor.data + (uintptr_t)m->dl_tensor.byte_offset) : 0ULL;
    PyObject *out = Py_BuildValue("(iiKiK)", (int)m->dl_tensor.device.device_type, (int)m->dl_tensor.device.device_id, addr, (int)m->dl_tensor.ndim, (unsigned long long)elems);
    if (m->deleter) m->deleter(m);
    return out;
}

"#
    );
}

fn emit_c_builtin_interop_exporters(out: &mut String) {
    out.push_str(
        r#"static PyObject *py_kolv_export_arrow_f64(PyObject *self, PyObject *arg) {
    (void)self;
    KolvPyArrowExport *ex = (KolvPyArrowExport *)calloc(1, sizeof(KolvPyArrowExport));
    if (!ex) return PyErr_NoMemory();
    if (PyObject_GetBuffer(arg, &ex->view, PyBUF_C_CONTIGUOUS) != 0) { free(ex); return NULL; }
    ex->buffers[0] = NULL;
    ex->buffers[1] = ex->view.buf;
    ex->array.length = (int64_t)(ex->view.len / 8);
    ex->array.n_buffers = 2;
    ex->array.buffers = ex->buffers;
    ex->array.release = kolv_release_arrow_export;
    ex->array.private_data = ex;
    PyObject *cap = PyCapsule_New(&ex->array, "arrow_array", kolv_arrow_capsule_destructor);
    if (!cap) { kolv_release_arrow_export(&ex->array); return NULL; }
    return cap;
}

static PyObject *py_kolv_export_arrow_device_f64(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *buf_obj = NULL; int dev_type = 1; long long dev_id = 0;
    if (!PyArg_ParseTuple(args, "O|iL", &buf_obj, &dev_type, &dev_id)) return NULL;
    KolvPyArrowDeviceExport *ex = (KolvPyArrowDeviceExport *)calloc(1, sizeof(KolvPyArrowDeviceExport));
    if (!ex) return PyErr_NoMemory();
    if (PyObject_GetBuffer(buf_obj, &ex->view, PyBUF_C_CONTIGUOUS) != 0) { free(ex); return NULL; }
    ex->buffers[0] = NULL;
    ex->buffers[1] = ex->view.buf;
    ex->dev.array.length = (int64_t)(ex->view.len / 8);
    ex->dev.array.n_buffers = 2;
    ex->dev.array.buffers = ex->buffers;
    ex->dev.array.release = kolv_release_arrow_device_export;
    ex->dev.array.private_data = ex;
    ex->dev.device_type = (int32_t)dev_type;
    ex->dev.device_id = (int64_t)dev_id;
    PyObject *cap = PyCapsule_New(&ex->dev, "arrow_device_array", kolv_arrow_device_capsule_destructor);
    if (!cap) { kolv_release_arrow_device_export(&ex->dev.array); return NULL; }
    return cap;
}

static PyObject *py_kolv_export_dlpack_f64(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *buf_obj = NULL; int dev_type = 1; int dev_id = 0;
    if (!PyArg_ParseTuple(args, "O|ii", &buf_obj, &dev_type, &dev_id)) return NULL;
    KolvPyDlPackExport *ex = (KolvPyDlPackExport *)calloc(1, sizeof(KolvPyDlPackExport));
    if (!ex) return PyErr_NoMemory();
    if (PyObject_GetBuffer(buf_obj, &ex->view, PyBUF_C_CONTIGUOUS) != 0) { free(ex); return NULL; }
    ex->shape[0] = (int64_t)(ex->view.len / 8);
    ex->strides[0] = 1;
    ex->managed.dl_tensor.data = ex->view.buf;
    ex->managed.dl_tensor.device.device_type = (int32_t)dev_type;
    ex->managed.dl_tensor.device.device_id = (int32_t)dev_id;
    ex->managed.dl_tensor.ndim = 1;
    ex->managed.dl_tensor.dtype.code = 2;
    ex->managed.dl_tensor.dtype.bits = 64;
    ex->managed.dl_tensor.dtype.lanes = 1;
    ex->managed.dl_tensor.shape = ex->shape;
    ex->managed.dl_tensor.strides = ex->strides;
    ex->managed.manager_ctx = ex;
    ex->managed.deleter = kolv_release_dlpack_export;
    PyObject *cap = PyCapsule_New(&ex->managed, "dltensor", kolv_dlpack_capsule_destructor);
    if (!cap) { kolv_release_dlpack_export(&ex->managed); return NULL; }
    return cap;
}

"#,
    );
}

fn emit_c_module_init(out: &mut String, spec: &PyModuleSpec) {
    let _ = writeln!(out, "static PyMethodDef kolv_module_methods[] = {{");
    for f in &spec.functions {
        let _ = writeln!(
            out,
            "    {{\"{name}\", pywrap_{name}, METH_VARARGS, NULL}},",
            name = f.name
        );
    }
    out.push_str(
        r#"    {"_kolv_alloc_count", py_kolv_alloc_count, METH_NOARGS, NULL},
    {"_kolv_free_count", py_kolv_free_count, METH_NOARGS, NULL},
    {"_kolv_live_allocs", py_kolv_live_allocs, METH_NOARGS, NULL},
    {"_kolv_last_kernel_allocs", py_kolv_last_kernel_allocs, METH_NOARGS, NULL},
    {"_kolv_reset_alloc_count", py_kolv_reset_alloc_count, METH_NOARGS, NULL},
    {"_kolv_deleter_call_count", py_kolv_deleter_call_count, METH_NOARGS, NULL},
    {"_kolv_buffer_ptr", py_kolv_buffer_ptr, METH_O, NULL},
    {"_kolv_arrow_data_ptr", py_kolv_arrow_data_ptr, METH_O, NULL},
    {"_kolv_arrow_device_info", py_kolv_arrow_device_info, METH_O, NULL},
    {"_kolv_dlpack_info", py_kolv_dlpack_info, METH_O, NULL},
    {"_kolv_export_arrow_f64", py_kolv_export_arrow_f64, METH_O, NULL},
    {"_kolv_export_arrow_device_f64", py_kolv_export_arrow_device_f64, METH_VARARGS, NULL},
    {"_kolv_export_dlpack_f64", py_kolv_export_dlpack_f64, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static int kolv_mod_exec(PyObject *module) {
#ifdef Py_MOD_GIL_NOT_USED
    if (PyModule_AddObject(module, "__kolv_gil_not_used__", PyBool_FromLong(1)) < 0) return -1;
#else
    if (PyModule_AddObject(module, "__kolv_gil_not_used__", PyBool_FromLong(0)) < 0) return -1;
#endif
"#,
    );
    let rt_mode = match spec.link_mode {
        RuntimeLinkMode::ZeroRuntime => "zero_runtime",
        RuntimeLinkMode::SchedRuntime => "sched_runtime",
    };
    let _ = writeln!(
        out,
        "    if (PyModule_AddStringConstant(module, \"__kolv_runtime_mode__\", \"{rt_mode}\") < 0) return -1;"
    );
    out.push_str(
        r"    return 0;
}

static PyModuleDef_Slot kolv_mod_slots[] = {
    {Py_mod_exec, (void *)kolv_mod_exec},
#ifdef Py_mod_gil
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};

",
    );
    let _ = writeln!(
        out,
        "static struct PyModuleDef kolv_module_def = {{\n    PyModuleDef_HEAD_INIT,\n    \"{}\",\n    NULL,\n    0,\n    kolv_module_methods,\n    kolv_mod_slots,\n    NULL,\n    NULL,\n    NULL\n}};\n\nPyMODINIT_FUNC PyInit_{}(void) {{\n    return PyModuleDef_Init(&kolv_module_def);\n}}",
        spec.module_name, spec.module_name
    );
}
