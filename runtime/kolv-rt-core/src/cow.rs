//! Copy-on-Write (`CowBuf`) buffer allocation and fast-path `kolv_cow_detach_if_shared`.

use core::ffi::c_void;

use crate::header::{BufHeader, FLAG_COW_SHARED, RcKind};
use crate::mem::{kolv_alloc, kolv_free};

/// Optional element-wise clone callback invoked during `kolv_cow_detach_if_shared`.
pub type CowCopyFn = extern "C" fn(dst: *mut c_void, src: *const c_void, len: usize);

/// Standard COW buffer header (`size = 24`, `align = 8`) stored immediately before payload data.
#[repr(C, align(8))]
#[derive(Debug)]
pub struct CowBuf {
    pub header: BufHeader,
    pub len: usize,
    pub cap: usize,
}

const _: () = assert!(core::mem::size_of::<CowBuf>() == 24 || core::mem::size_of::<usize>() != 8);
const _: () = assert!(core::mem::align_of::<CowBuf>() == 8);

/// Computes payload byte offset and total allocation `(size, align)` for a `CowBuf`.
#[inline]
pub const fn cow_layout(cap: usize, elem_size: usize, elem_align: usize) -> (usize, usize, usize) {
    let hdr_align = core::mem::align_of::<CowBuf>();
    let align = if elem_align > hdr_align {
        elem_align
    } else {
        hdr_align
    };
    let hdr_size = core::mem::size_of::<CowBuf>();
    let data_offset = (hdr_size + align - 1) & !(align - 1);
    let total_size = data_offset + cap.saturating_mul(elem_size);
    (data_offset, total_size, align)
}

/// Returns a raw pointer to element payload bytes inside `buf`.
///
/// # Safety
/// `buf` must be a non-null [`CowBuf`] allocated with matching `elem_align`.
#[inline]
pub unsafe fn cow_data_ptr(buf: *mut CowBuf, elem_align: usize) -> *mut u8 {
    let (data_offset, _, _) = cow_layout(0, 0, elem_align);
    // SAFETY: Caller guarantees `buf` was allocated with payload at `data_offset`.
    unsafe { buf.cast::<u8>().add(data_offset) }
}

/// Allocates a new zero-length [`CowBuf`] holding up to `cap` elements.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_cow_alloc(
    cap: usize,
    elem_size: usize,
    elem_align: usize,
    kind: u8,
) -> *mut CowBuf {
    let (_offset, total_size, align) = cow_layout(cap, elem_size, elem_align.max(1));
    let raw = kolv_alloc(total_size, align);
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    #[allow(clippy::cast_ptr_alignment)]
    let buf = raw.cast::<CowBuf>();
    // SAFETY: `raw` is non-null and aligned to `align >= align_of::<CowBuf>() == 8`.
    unsafe {
        buf.write(CowBuf {
            header: BufHeader::new(RcKind::from_bits(kind), 0, 1),
            len: 0,
            cap,
        });
    }
    buf
}

/// Fast-path uniqueness check (`!is_immortal() && rc == 1`) with COW copy-detach on shared buffers.
///
/// # Safety
/// `buf` must be null or point to a valid [`CowBuf`] with `len <= cap` elements of `(elem_size, elem_align)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_cow_detach_if_shared(
    buf: *mut CowBuf,
    elem_size: usize,
    elem_align: usize,
    copy_fn: Option<CowCopyFn>,
) -> *mut CowBuf {
    if buf.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `buf` points to a valid live `CowBuf`.
    let hdr_ref = unsafe { &(*buf).header };
    if !hdr_ref.is_immortal() && hdr_ref.is_unique() {
        return buf;
    }

    // SAFETY: Caller guarantees valid initialized header fields.
    let (len, cap, kind) = unsafe { ((*buf).len, (*buf).cap, (*buf).header.kind()) };
    let new_buf = kolv_cow_alloc(
        cap.max(len),
        elem_size,
        elem_align,
        RcKind::LocalNonAtomic as u8,
    );
    if new_buf.is_null() {
        return core::ptr::null_mut();
    }

    if len > 0 && elem_size > 0 {
        // SAFETY: Both `buf` and `new_buf` are valid allocations with matching `elem_align`.
        let src = unsafe { cow_data_ptr(buf, elem_align.max(1)) };
        // SAFETY: `new_buf` was allocated for `cap.max(len)` elements.
        let dst = unsafe { cow_data_ptr(new_buf, elem_align.max(1)) };
        if let Some(f) = copy_fn {
            f(dst.cast::<c_void>(), src.cast::<c_void>(), len);
        } else {
            // SAFETY: Distinct heap buffers contain non-overlapping byte slices of `len * elem_size`.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, len * elem_size) };
        }
    }

    // SAFETY: `new_buf` is newly allocated and owned exclusively by the caller.
    unsafe {
        (*new_buf).len = len;
        (*new_buf).header.set_flag(FLAG_COW_SHARED);
    }

    let should_free_old = match kind {
        RcKind::LocalNonAtomic => hdr_ref.dec_local(),
        RcKind::SharedAtomic | RcKind::CapsuleMutexAtomic => hdr_ref.dec_atomic(),
        RcKind::StaticImmortal => false,
    };
    if should_free_old {
        // SAFETY: `buf` refcount hit 0 and no remaining references exist.
        unsafe { kolv_cow_free(buf, elem_size, elem_align) };
    }
    new_buf
}

/// Releases the heap allocation backing `buf`.
///
/// # Safety
/// `buf` must be null or previously allocated via `kolv_cow_alloc` with zero surviving references.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_cow_free(buf: *mut CowBuf, elem_size: usize, elem_align: usize) {
    if buf.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `buf` is valid prior to deallocation.
    let cap = unsafe { (*buf).cap };
    let (_offset, total_size, align) = cow_layout(cap, elem_size, elem_align.max(1));
    // SAFETY: Matches the exact `(total_size, align)` passed to `kolv_alloc`.
    unsafe { kolv_free(buf.cast::<u8>(), total_size, align) };
}
