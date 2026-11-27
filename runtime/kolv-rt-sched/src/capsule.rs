//! Thread-safe `Shared[T]`, mutex-guarded `Capsule[T]`, and raw C-ABI capsule locks.

use core::marker::PhantomData;
use core::ptr::NonNull;

use kolv_rt_core::{
    BufHeader, CowBuf, CowCopyFn, RcKind, kolv_cow_detach_if_shared,
    mem::{kolv_alloc, kolv_free},
};
use parking_lot::{Mutex, RawMutex, lock_api::RawMutex as _};

#[repr(C)]
struct SharedInner<T> {
    header: BufHeader,
    value: T,
}

/// Deeply immutable shared handle backed by atomic RC (`RcKind::SharedAtomic`).
#[derive(Debug)]
pub struct Shared<T> {
    ptr: NonNull<SharedInner<T>>,
    _marker: PhantomData<T>,
}

// SAFETY: `Shared<T>` requires `T: Send + Sync` and manages refcounts atomically.
unsafe impl<T: Send + Sync> Send for Shared<T> {}
// SAFETY: `Shared<T>` only provides shared `&T` access once initialized.
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(value: T) -> Self {
        let layout_size = core::mem::size_of::<SharedInner<T>>();
        let layout_align = core::mem::align_of::<SharedInner<T>>();
        let raw = kolv_alloc(layout_size, layout_align);
        assert!(!raw.is_null(), "out of memory allocating Shared<T>");
        #[allow(clippy::cast_ptr_alignment)]
        let typed = raw.cast::<SharedInner<T>>();
        // SAFETY: `raw` is non-null and aligned for `SharedInner<T>`.
        unsafe {
            typed.write(SharedInner {
                header: BufHeader::new(RcKind::SharedAtomic, 0, 1),
                value,
            });
        }
        // SAFETY: `typed` was verified non-null above.
        Self {
            ptr: unsafe { NonNull::new_unchecked(typed) },
            _marker: PhantomData,
        }
    }

    pub fn get(&self) -> &T {
        // SAFETY: `ptr` remains live for the lifetime of `&self` (`rc >= 1`).
        unsafe { &self.ptr.as_ref().value }
    }

    pub fn ref_count(&self) -> u64 {
        // SAFETY: `ptr` points to a live `SharedInner<T>`.
        unsafe { self.ptr.as_ref().header.count() }
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        // SAFETY: `ptr` is live while `self` exists.
        unsafe { self.ptr.as_ref().header.inc_atomic() };
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: `ptr` is valid and owned (`rc >= 1`).
        let drop_now = unsafe { self.ptr.as_ref().header.dec_atomic() };
        if drop_now {
            // SAFETY: Last reference dropped; run destructor and free storage.
            unsafe {
                core::ptr::drop_in_place(&raw mut (*self.ptr.as_ptr()).value);
                kolv_free(
                    self.ptr.as_ptr().cast::<u8>(),
                    core::mem::size_of::<SharedInner<T>>(),
                    core::mem::align_of::<SharedInner<T>>(),
                );
            }
        }
    }
}

/// Mutual-exclusion synchronized container paired with `kolv_cow_detach_if_shared` exit guards.
#[derive(Debug)]
pub struct Capsule<T> {
    header: BufHeader,
    inner: Mutex<T>,
}

impl<T> Capsule<T> {
    pub const fn new(value: T) -> Self {
        Self {
            header: BufHeader::new(RcKind::CapsuleMutexAtomic, 0, 1),
            inner: Mutex::new(value),
        }
    }

    pub fn header(&self) -> &BufHeader {
        &self.header
    }

    /// Executes `f` under exclusive lock access to the protected `T`.
    pub fn lock<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let mut guard = self.inner.lock();
        f(&mut *guard)
    }

    /// Ensures a [`CowBuf`] leaving `Capsule.lock` detaches if retained by the capsule (`rc > 1`).
    ///
    /// # Safety
    /// `buf` must be null or point to a valid [`CowBuf`] storing elements of `(elem_size, elem_align)`.
    pub unsafe fn detach_cow_return(
        buf: *mut CowBuf,
        elem_size: usize,
        elem_align: usize,
        copy_fn: Option<CowCopyFn>,
    ) -> *mut CowBuf {
        // SAFETY: Preconditions forwarded directly from caller.
        unsafe { kolv_cow_detach_if_shared(buf, elem_size, elem_align, copy_fn) }
    }
}

/// Raw C-ABI synchronized capsule wrapper for JIT/AOT compiled code.
#[repr(C)]
pub struct RawCapsule {
    pub header: BufHeader,
    pub mutex: RawMutex,
    pub payload_size: usize,
}

impl core::fmt::Debug for RawCapsule {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RawCapsule")
            .field("header", &self.header)
            .field("payload_size", &self.payload_size)
            .finish_non_exhaustive()
    }
}

/// Allocates a raw C-ABI [`RawCapsule`] followed inline by `payload_size` zeroed bytes.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_capsule_raw_new(
    payload_size: usize,
    payload_align: usize,
) -> *mut RawCapsule {
    let align = payload_align.max(core::mem::align_of::<RawCapsule>());
    let hdr_size = core::mem::size_of::<RawCapsule>();
    let offset = (hdr_size + align - 1) & !(align - 1);
    let total = offset + payload_size;
    let raw = kolv_alloc(total, align);
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    #[allow(clippy::cast_ptr_alignment)]
    let cap = raw.cast::<RawCapsule>();
    // SAFETY: `raw` is properly sized and aligned for `RawCapsule` + inline payload.
    unsafe {
        cap.write(RawCapsule {
            header: BufHeader::new(RcKind::CapsuleMutexAtomic, 0, 1),
            mutex: RawMutex::INIT,
            payload_size,
        });
        core::ptr::write_bytes(raw.add(offset), 0, payload_size);
    }
    cap
}

/// Acquires the raw capsule lock and returns the mutable payload pointer.
///
/// # Safety
/// `cap` must point to a live [`RawCapsule`] matching `payload_align`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_capsule_raw_lock(
    cap: *mut RawCapsule,
    payload_align: usize,
) -> *mut core::ffi::c_void {
    if cap.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Caller guarantees live `RawCapsule`.
    unsafe { (*cap).mutex.lock() };
    let align = payload_align.max(core::mem::align_of::<RawCapsule>());
    let offset = (core::mem::size_of::<RawCapsule>() + align - 1) & !(align - 1);
    // SAFETY: Offset points directly to inline payload inside the allocation.
    unsafe { cap.cast::<u8>().add(offset).cast::<core::ffi::c_void>() }
}

/// Releases the raw capsule mutex.
///
/// # Safety
/// `cap` must currently be locked by the calling thread via `kolv_capsule_raw_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_capsule_raw_unlock(cap: *mut RawCapsule) {
    if !cap.is_null() {
        // SAFETY: Caller holds the lock and passes a valid `RawCapsule`.
        unsafe { (*cap).mutex.unlock() };
    }
}

/// Releases a [`RawCapsule`] allocation when its reference count drops to zero.
///
/// # Safety
/// `cap` must point to a live [`RawCapsule`] with no active lock holders.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_capsule_raw_free(cap: *mut RawCapsule, payload_align: usize) {
    if cap.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `cap` is valid and ready for release.
    let drop_now = unsafe { (*cap).header.dec_atomic() };
    if drop_now {
        // SAFETY: Last owner freeing exact layout allocated in `kolv_capsule_raw_new`.
        unsafe {
            let align = payload_align.max(core::mem::align_of::<RawCapsule>());
            let offset = (core::mem::size_of::<RawCapsule>() + align - 1) & !(align - 1);
            let total = offset + (*cap).payload_size;
            kolv_free(cap.cast::<u8>(), total, align);
        }
    }
}
