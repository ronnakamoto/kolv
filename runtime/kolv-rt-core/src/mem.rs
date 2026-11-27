//! Swappable C-ABI allocation hooks and atomic allocation telemetry counters.

use alloc::alloc::{Layout, alloc, dealloc, realloc};
use core::ffi::c_void;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// C ABI allocator hook table overridable by embedded hosts, Python/WASM runtimes, or harnesses.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AllocatorVtable {
    pub alloc_fn: extern "C" fn(ctx: *mut c_void, size: usize, align: usize) -> *mut u8,
    pub realloc_fn: extern "C" fn(
        ctx: *mut c_void,
        ptr: *mut u8,
        old_size: usize,
        align: usize,
        new_size: usize,
    ) -> *mut u8,
    pub free_fn: extern "C" fn(ctx: *mut c_void, ptr: *mut u8, size: usize, align: usize),
    pub ctx: *mut c_void,
}

static ACTIVE_ALLOCATOR: AtomicPtr<AllocatorVtable> = AtomicPtr::new(core::ptr::null_mut());
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);

extern "C" fn default_alloc(_ctx: *mut c_void, size: usize, align: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(size.max(1), align.max(1)) else {
        return core::ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero size and valid power-of-two/checked alignment.
    unsafe { alloc(layout) }
}

extern "C" fn default_realloc(
    _ctx: *mut c_void,
    ptr: *mut u8,
    old_size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(old_size.max(1), align.max(1)) else {
        return core::ptr::null_mut();
    };
    if ptr.is_null() {
        return default_alloc(core::ptr::null_mut(), new_size, align);
    }
    // SAFETY: `ptr` was allocated with `layout` and `new_size.max(1)` is non-zero.
    unsafe { realloc(ptr, layout, new_size.max(1)) }
}

extern "C" fn default_free(_ctx: *mut c_void, ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size.max(1), align.max(1)) {
        // SAFETY: `ptr` matches the original non-zero `layout`.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Overrides the active allocator hooks; passing null restores the default `alloc` backend.
///
/// # Safety
/// If `vtable` is non-null, it must remain valid for all subsequent allocation calls until reset.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_set_allocator(vtable: *const AllocatorVtable) {
    ACTIVE_ALLOCATOR.store(vtable.cast_mut(), Ordering::Release);
}

/// Allocates `size` bytes aligned to `align`.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_alloc(size: usize, align: usize) -> *mut u8 {
    ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    let vt = ACTIVE_ALLOCATOR.load(Ordering::Acquire);
    if !vt.is_null() {
        // SAFETY: Caller registering `kolv_set_allocator` guarantees live `AllocatorVtable`.
        let v = unsafe { &*vt };
        return (v.alloc_fn)(v.ctx, size, align);
    }
    default_alloc(core::ptr::null_mut(), size, align)
}

/// Resizes an allocation created by `kolv_alloc`.
///
/// # Safety
/// `ptr` must be null or a live allocation obtained with `(old_size, align)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_realloc(
    ptr: *mut u8,
    old_size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    if ptr.is_null() {
        return kolv_alloc(new_size, align);
    }
    let vt = ACTIVE_ALLOCATOR.load(Ordering::Acquire);
    if !vt.is_null() {
        // SAFETY: Caller guarantees live `AllocatorVtable` and valid `ptr`.
        let v = unsafe { &*vt };
        return (v.realloc_fn)(v.ctx, ptr, old_size, align, new_size);
    }
    default_realloc(core::ptr::null_mut(), ptr, old_size, align, new_size)
}

/// Frees an allocation obtained from `kolv_alloc` or `kolv_realloc`.
///
/// # Safety
/// `ptr` must be null or previously returned by `kolv_alloc`/`kolv_realloc` with matching `(size, align)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_free(ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() {
        return;
    }
    FREE_COUNT.fetch_add(1, Ordering::Relaxed);
    let vt = ACTIVE_ALLOCATOR.load(Ordering::Acquire);
    if !vt.is_null() {
        // SAFETY: Caller guarantees live `AllocatorVtable`.
        let v = unsafe { &*vt };
        (v.free_fn)(v.ctx, ptr, size, align);
        return;
    }
    default_free(core::ptr::null_mut(), ptr, size, align);
}

#[unsafe(no_mangle)]
pub extern "C" fn kolv_alloc_count() -> usize {
    ALLOC_COUNT.load(Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn kolv_free_count() -> usize {
    FREE_COUNT.load(Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn kolv_reset_alloc_count() {
    ALLOC_COUNT.store(0, Ordering::Relaxed);
    FREE_COUNT.store(0, Ordering::Relaxed);
}
