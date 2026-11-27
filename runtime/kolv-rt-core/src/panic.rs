//! Swappable C-ABI panic hook ensuring Kolv panics never unwind across C FFI boundaries.

use core::sync::atomic::{AtomicPtr, Ordering};

pub type PanicHook = extern "C" fn(msg_ptr: *const u8, msg_len: usize);

static PANIC_HOOK: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Installs a host panic callback (pass null to clear).
#[unsafe(no_mangle)]
pub extern "C" fn kolv_set_panic_hook(hook: Option<PanicHook>) {
    let raw = hook.map_or(core::ptr::null_mut(), |h| h as *mut ());
    PANIC_HOOK.store(raw, Ordering::Release);
}

/// Reports a runtime failure cleanly through the registered hook without C-FFI unwinding.
///
/// # Safety
/// If `msg_ptr` is non-null, it must be readable for `msg_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_panic(msg_ptr: *const u8, msg_len: usize) {
    let raw = PANIC_HOOK.load(Ordering::Acquire);
    if !raw.is_null() {
        // SAFETY: `raw` was stored from a valid `PanicHook` function pointer in `kolv_set_panic_hook`.
        let hook: PanicHook = unsafe { core::mem::transmute(raw) };
        hook(msg_ptr, msg_len);
    }
}
