//! Zero-copy foreign buffer wrappers (`ForeignBuf`) for C / Arrow / DLPack interoperability.

use core::ffi::c_void;

use crate::header::{BufHeader, FLAG_FOREIGN, RcKind};
use crate::mem::{kolv_alloc, kolv_free};

/// External deleter invoked when the last reference to a [`ForeignBuf`] drops.
pub type ForeignDeleter = extern "C" fn(ctx: *mut c_void, data: *mut u8, len: usize);

/// Thread-safe external view handle bridging C, Arrow, and DLPack memory into Kolv `Slice[T]`.
#[repr(C, align(8))]
#[derive(Debug)]
pub struct ForeignBuf {
    pub header: BufHeader,
    pub data: *mut u8,
    pub len: usize,
    pub deleter: Option<ForeignDeleter>,
    pub deleter_ctx: *mut c_void,
}

const _: () = assert!(core::mem::align_of::<ForeignBuf>() == 8);

/// Allocates a retain-counted wrapper over `(data, len)` without copying backing bytes.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_foreign_buf_new(
    data: *mut u8,
    len: usize,
    deleter: Option<ForeignDeleter>,
    deleter_ctx: *mut c_void,
) -> *mut ForeignBuf {
    let size = core::mem::size_of::<ForeignBuf>();
    let align = core::mem::align_of::<ForeignBuf>();
    let raw = kolv_alloc(size, align);
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    #[allow(clippy::cast_ptr_alignment)]
    let out = raw.cast::<ForeignBuf>();
    // SAFETY: `out` is properly sized and aligned for `ForeignBuf`.
    unsafe {
        out.write(ForeignBuf {
            header: BufHeader::new(RcKind::SharedAtomic, FLAG_FOREIGN, 1),
            data,
            len,
            deleter,
            deleter_ctx,
        });
    }
    out
}

/// Atomically increments the retain count of a [`ForeignBuf`].
///
/// # Safety
/// `buf` must be null or point to a live [`ForeignBuf`] allocated by `kolv_foreign_buf_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_foreign_buf_retain(buf: *mut ForeignBuf) {
    if !buf.is_null() {
        // SAFETY: Caller guarantees live `ForeignBuf`.
        unsafe { (*buf).header.inc_atomic() };
    }
}

/// Atomically releases a [`ForeignBuf`], running `deleter` once on the final release.
///
/// # Safety
/// `buf` must be null or a valid [`ForeignBuf`] with active count `>= 1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_foreign_buf_release(buf: *mut ForeignBuf) {
    if buf.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `buf` is valid with count >= 1.
    let drop_now = unsafe { (*buf).header.dec_atomic() };
    if drop_now {
        // SAFETY: Only the thread observing final release reads fields and frees `buf`.
        unsafe {
            let deleter = (*buf).deleter;
            let ctx = (*buf).deleter_ctx;
            let data = (*buf).data;
            let len = (*buf).len;
            if let Some(f) = deleter {
                f(ctx, data, len);
            }
            kolv_free(
                buf.cast::<u8>(),
                core::mem::size_of::<ForeignBuf>(),
                core::mem::align_of::<ForeignBuf>(),
            );
        }
    }
}
