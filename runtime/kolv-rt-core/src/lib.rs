//! Zero-runtime `#![no_std]` core C-ABI library for Kolv.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod abi_interop;
pub mod cow;
pub mod foreign;
pub mod header;
pub mod mem;
pub mod panic;

pub use abi_interop::{
    ARROW_DEVICE_CPU, ARROW_DEVICE_CUDA, ARROW_DEVICE_METAL, ARROW_FLAG_DICTIONARY_ORDERED,
    ARROW_FLAG_MAP_KEYS_SORTED, ARROW_FLAG_NULLABLE, ArrowArray, ArrowArrayStream,
    ArrowDeviceArray, ArrowSchema, DLDataType, DLDevice, DLManagedTensor, DLManagedTensorVersioned,
    DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION, DLPackVersion, DLTensor, KDL_BFLOAT, KDL_BOOL,
    KDL_CPU, KDL_CUDA, KDL_FLOAT, KDL_INT, KDL_METAL, KDL_UINT,
};

pub use cow::{
    CowBuf, CowCopyFn, cow_data_ptr, cow_layout, kolv_cow_alloc, kolv_cow_detach_if_shared,
    kolv_cow_free,
};
pub use foreign::{
    ForeignBuf, ForeignDeleter, kolv_foreign_buf_new, kolv_foreign_buf_release,
    kolv_foreign_buf_retain,
};
pub use header::{
    BufHeader, DropFn, FLAG_COW_SHARED, FLAG_FOREIGN, RC_MAX, RcKind, kolv_rc_dec_atomic,
    kolv_rc_dec_local, kolv_rc_drop_local, kolv_rc_inc_atomic, kolv_rc_inc_local,
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    static ALLOC_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_MSG_LEN: AtomicUsize = AtomicUsize::new(0);
    static DELETER_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DROP_CB_CALLS: AtomicUsize = AtomicUsize::new(0);
    static CUSTOM_ALLOCS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn test_panic_hook(_ptr: *const u8, len: usize) {
        HOOK_MSG_LEN.store(len, Ordering::SeqCst);
    }

    extern "C" fn test_deleter(_ctx: *mut c_void, _data: *mut u8, len: usize) {
        DELETER_CALLS.fetch_add(len.max(1), Ordering::SeqCst);
    }

    extern "C" fn test_drop_cb(_ptr: *mut c_void) {
        DROP_CB_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    extern "C" fn counting_alloc(_ctx: *mut c_void, size: usize, align: usize) -> *mut u8 {
        CUSTOM_ALLOCS.fetch_add(1, Ordering::SeqCst);
        let layout =
            std::alloc::Layout::from_size_align(size.max(1), align.max(1)).expect("layout");
        // SAFETY: Valid non-zero layout.
        unsafe { std::alloc::alloc(layout) }
    }

    extern "C" fn counting_realloc(
        _ctx: *mut c_void,
        ptr: *mut u8,
        old_size: usize,
        align: usize,
        new_size: usize,
    ) -> *mut u8 {
        let layout =
            std::alloc::Layout::from_size_align(old_size.max(1), align.max(1)).expect("layout");
        // SAFETY: Valid live allocation.
        unsafe { std::alloc::realloc(ptr, layout, new_size.max(1)) }
    }

    extern "C" fn counting_free(_ctx: *mut c_void, ptr: *mut u8, size: usize, align: usize) {
        let layout =
            std::alloc::Layout::from_size_align(size.max(1), align.max(1)).expect("layout");
        // SAFETY: Matches `counting_alloc`.
        unsafe { std::alloc::dealloc(ptr, layout) }
    }

    #[test]
    fn header_bitfields_saturation_and_immortal_semantics() {
        let hdr = BufHeader::new(RcKind::LocalNonAtomic, FLAG_COW_SHARED, 1);
        assert_eq!(hdr.kind(), RcKind::LocalNonAtomic);
        assert_eq!(hdr.flags(), FLAG_COW_SHARED);
        assert_eq!(hdr.count(), 1);
        assert!(hdr.is_unique());

        hdr.inc_local();
        assert_eq!(hdr.count(), 2);
        assert!(!hdr.is_unique());
        assert!(!hdr.dec_local());
        assert!(hdr.dec_local());

        let immortal = BufHeader::new(RcKind::StaticImmortal, 0, 1);
        assert!(immortal.is_immortal());
        assert!(!immortal.is_unique());
        immortal.inc_local();
        assert!(!immortal.dec_local());
        assert!(!immortal.dec_atomic());

        let saturated = BufHeader::new(RcKind::SharedAtomic, 0, RC_MAX);
        saturated.inc_atomic();
        assert_eq!(saturated.count(), RC_MAX);
        assert!(!saturated.dec_atomic());

        let local_cb = BufHeader::new(RcKind::LocalNonAtomic, 0, 1);
        let ptr = &raw const local_cb;
        // SAFETY: `ptr` points to live `BufHeader` `local_cb`.
        unsafe { header::kolv_rc_drop_local(ptr.cast_mut(), Some(test_drop_cb)) };
        assert_eq!(DROP_CB_CALLS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cow_detach_fast_path_and_shared_copy() {
        let _guard = ALLOC_TEST_LOCK.lock().expect("lock");
        let elem_size = core::mem::size_of::<u64>();
        let elem_align = core::mem::align_of::<u64>();
        let buf = kolv_cow_alloc(4, elem_size, elem_align, RcKind::LocalNonAtomic as u8);
        assert!(!buf.is_null());

        // SAFETY: `buf` was just allocated with space for 4 `u64` elements.
        unsafe {
            let raw = cow_data_ptr(buf, elem_align);
            assert_eq!(raw.align_offset(elem_align), 0);
            #[allow(clippy::cast_ptr_alignment)]
            let data = raw.cast::<u64>();
            data.add(0).write(10);
            data.add(1).write(20);
            (*buf).len = 2;
        }

        mem::kolv_reset_alloc_count();
        // Unique fast path (`rc == 1`) returns identical pointer with 0 allocations.
        // SAFETY: `buf` is valid and live.
        let fast = unsafe { kolv_cow_detach_if_shared(buf, elem_size, elem_align, None) };
        assert_eq!(fast, buf);
        assert_eq!(mem::kolv_alloc_count(), 0);

        // Bump refcount to 2 -> detach allocates fresh unique copy and drops refcount on original.
        // SAFETY: `buf` is valid and live.
        unsafe { (*buf).header.inc_local() };
        // SAFETY: `buf` has count 2 and initialized payload.
        let detached = unsafe { kolv_cow_detach_if_shared(buf, elem_size, elem_align, None) };
        assert_ne!(detached, buf);
        assert_eq!(mem::kolv_alloc_count(), 1);
        // SAFETY: Both `buf` and `detached` remain valid (`buf` rc dropped from 2 -> 1).
        unsafe {
            assert_eq!((*buf).header.count(), 1);
            assert_eq!((*detached).header.count(), 1);
            assert_eq!((*detached).len, 2);
            let raw_d = cow_data_ptr(detached, elem_align);
            assert_eq!(raw_d.align_offset(elem_align), 0);
            #[allow(clippy::cast_ptr_alignment)]
            let d = raw_d.cast::<u64>();
            assert_eq!(d.add(0).read(), 10);
            assert_eq!(d.add(1).read(), 20);
            kolv_cow_free(buf, elem_size, elem_align);
            kolv_cow_free(detached, elem_size, elem_align);
        }
    }

    #[test]
    fn custom_allocator_vtable_override() {
        let _guard = ALLOC_TEST_LOCK.lock().expect("lock");
        CUSTOM_ALLOCS.store(0, Ordering::SeqCst);
        let vt = mem::AllocatorVtable {
            alloc_fn: counting_alloc,
            realloc_fn: counting_realloc,
            free_fn: counting_free,
            ctx: core::ptr::null_mut(),
        };
        // SAFETY: `vt` remains live for the duration of the override until reset to null below.
        unsafe { mem::kolv_set_allocator(&raw const vt) };
        let p = mem::kolv_alloc(32, 8);
        assert!(!p.is_null());
        assert_eq!(CUSTOM_ALLOCS.load(Ordering::SeqCst), 1);
        // SAFETY: `p` allocated with `counting_alloc` above; resets global vtable right after.
        unsafe {
            mem::kolv_free(p, 32, 8);
            mem::kolv_set_allocator(core::ptr::null());
        }
    }

    #[test]
    fn foreign_buffer_retains_and_runs_deleter_on_zero() {
        let _guard = ALLOC_TEST_LOCK.lock().expect("lock");
        DELETER_CALLS.store(0, Ordering::SeqCst);
        let mut raw_data = [1u8, 2, 3, 4];
        let fb = kolv_foreign_buf_new(
            raw_data.as_mut_ptr(),
            raw_data.len(),
            Some(test_deleter),
            core::ptr::null_mut(),
        );
        assert!(!fb.is_null());

        // SAFETY: `fb` has refcount 1; retain raises to 2, two releases run deleter once.
        unsafe {
            kolv_foreign_buf_retain(fb);
            assert_eq!((*fb).header.count(), 2);
            kolv_foreign_buf_release(fb);
            assert_eq!(DELETER_CALLS.load(Ordering::SeqCst), 0);
            kolv_foreign_buf_release(fb);
        }
        assert_eq!(DELETER_CALLS.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn panic_hook_receives_message_length() {
        panic::kolv_set_panic_hook(Some(test_panic_hook));
        let msg = b"bounds failed";
        // SAFETY: `msg` pointer is readable for `msg.len()` bytes.
        unsafe { panic::kolv_panic(msg.as_ptr(), msg.len()) };
        assert_eq!(HOOK_MSG_LEN.load(Ordering::SeqCst), msg.len());
        panic::kolv_set_panic_hook(None);
    }
}
