//! Bit-exact C-ABI definitions matching Apache Arrow C Data / C Device Data
//! (`arrow/c/abi.h`) and DLPack (`dlpack/dlpack.h`) headers.

use core::ffi::{c_char, c_int, c_void};

/// Arrow CPU device type code matching `ARROW_DEVICE_CPU` in `arrow/c/abi.h`.
pub const ARROW_DEVICE_CPU: i32 = 1;
/// Arrow CUDA device type code matching `ARROW_DEVICE_CUDA` in `arrow/c/abi.h`.
pub const ARROW_DEVICE_CUDA: i32 = 2;
/// Arrow Metal device type code matching `ARROW_DEVICE_METAL` in `arrow/c/abi.h`.
pub const ARROW_DEVICE_METAL: i32 = 8;

/// Arrow schema flag indicating dictionary keys are ordered.
pub const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
/// Arrow schema flag indicating nullable values.
pub const ARROW_FLAG_NULLABLE: i64 = 2;
/// Arrow schema flag indicating sorted map keys.
pub const ARROW_FLAG_MAP_KEYS_SORTED: i64 = 4;

/// DLPack version major number matching `DLPACK_MAJOR_VERSION`.
pub const DLPACK_MAJOR_VERSION: u32 = 1;
/// DLPack version minor number matching `DLPACK_MINOR_VERSION`.
pub const DLPACK_MINOR_VERSION: u32 = 0;

/// DLPack CPU device type (`kDLCPU`).
pub const KDL_CPU: i32 = 1;
/// DLPack CUDA device type (`kDLCUDA`).
pub const KDL_CUDA: i32 = 2;
/// DLPack Metal device type (`kDLMetal`).
pub const KDL_METAL: i32 = 8;

/// DLPack signed integer type code (`kDLInt`).
pub const KDL_INT: u8 = 0;
/// DLPack unsigned integer type code (`kDLUInt`).
pub const KDL_UINT: u8 = 1;
/// DLPack IEEE floating-point type code (`kDLFloat`).
pub const KDL_FLOAT: u8 = 2;
/// DLPack bfloat type code (`kDLBfloat`).
pub const KDL_BFLOAT: u8 = 4;
/// DLPack boolean type code (`kDLBool`).
pub const KDL_BOOL: u8 = 6;

/// C-ABI `struct ArrowSchema` matching `arrow/c/abi.h`.
#[repr(C)]
#[derive(Debug)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

/// C-ABI `struct ArrowArray` matching `arrow/c/abi.h`.
#[repr(C)]
#[derive(Debug)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

/// C-ABI `struct ArrowDeviceArray` matching `arrow/c/abi.h`.
#[repr(C)]
#[derive(Debug)]
pub struct ArrowDeviceArray {
    pub array: ArrowArray,
    pub device_id: i64,
    pub device_type: i32,
    pub sync_event: *mut c_void,
    pub reserved: [i64; 3],
}

/// C-ABI `struct ArrowArrayStream` matching `arrow/c/abi.h`.
#[repr(C)]
#[derive(Debug)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

/// C-ABI `DLDevice` matching `dlpack/dlpack.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

/// C-ABI `DLDataType` matching `dlpack/dlpack.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

/// C-ABI `DLTensor` matching `dlpack/dlpack.h`.
#[repr(C)]
#[derive(Debug)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// C-ABI `DLManagedTensor` matching `dlpack/dlpack.h`.
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// C-ABI `DLPackVersion` matching `dlpack/dlpack.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

/// C-ABI `DLManagedTensorVersioned` matching `dlpack/dlpack.h`.
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}
