//! 64-bit `BufHeader` layout and local/atomic RC operations matching `docs/abi.md`.

use core::sync::atomic::{AtomicU64, Ordering, fence};

const KIND_SHIFT: u32 = 62;
const FLAGS_SHIFT: u32 = 56;
const FLAGS_MASK: u64 = 0x3F << FLAGS_SHIFT;
pub const RC_MAX: u64 = (1u64 << 56) - 1;

pub const FLAG_FOREIGN: u8 = 1 << 0;
pub const FLAG_COW_SHARED: u8 = 1 << 1;

/// Reference-counting discipline encoded in bits `[63:62]` of [`BufHeader`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RcKind {
    LocalNonAtomic = 0,
    SharedAtomic = 1,
    CapsuleMutexAtomic = 2,
    StaticImmortal = 3,
}

impl RcKind {
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0 => Self::LocalNonAtomic,
            1 => Self::SharedAtomic,
            2 => Self::CapsuleMutexAtomic,
            _ => Self::StaticImmortal,
        }
    }
}

/// 64-bit object/buffer header (`size = 8`, `align = 8`).
#[repr(C, align(8))]
#[derive(Debug)]
pub struct BufHeader {
    raw: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<BufHeader>() == 8);
const _: () = assert!(core::mem::align_of::<BufHeader>() == 8);

impl BufHeader {
    /// Creates a new header with the given `kind`, 6-bit `flags`, and saturated initial count.
    pub const fn new(kind: RcKind, flags: u8, init_count: u64) -> Self {
        let clamped = if init_count > RC_MAX {
            RC_MAX
        } else {
            init_count
        };
        let raw =
            ((kind as u64) << KIND_SHIFT) | (((flags & 0x3F) as u64) << FLAGS_SHIFT) | clamped;
        Self {
            raw: AtomicU64::new(raw),
        }
    }

    #[inline]
    pub fn raw_bits(&self) -> u64 {
        self.raw.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn kind(&self) -> RcKind {
        RcKind::from_bits((self.raw_bits() >> KIND_SHIFT) as u8)
    }

    #[inline]
    pub fn flags(&self) -> u8 {
        ((self.raw_bits() & FLAGS_MASK) >> FLAGS_SHIFT) as u8
    }

    #[inline]
    pub fn set_flag(&self, flag: u8) {
        let bit = ((flag & 0x3F) as u64) << FLAGS_SHIFT;
        if self.kind() == RcKind::SharedAtomic || self.kind() == RcKind::CapsuleMutexAtomic {
            self.raw.fetch_or(bit, Ordering::Relaxed);
        } else {
            let cur = self.raw.load(Ordering::Relaxed);
            self.raw.store(cur | bit, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn count(&self) -> u64 {
        self.raw_bits() & RC_MAX
    }

    #[inline]
    pub fn is_immortal(&self) -> bool {
        self.kind() == RcKind::StaticImmortal
    }

    #[inline]
    pub fn is_unique(&self) -> bool {
        !self.is_immortal() && self.count() == 1
    }

    /// Non-atomic increment for thread-local Perceus objects (`LocalNonAtomic`).
    #[inline]
    pub fn inc_local(&self) {
        let cur = self.raw.load(Ordering::Relaxed);
        if RcKind::from_bits((cur >> KIND_SHIFT) as u8) == RcKind::StaticImmortal {
            return;
        }
        let rc = cur & RC_MAX;
        if rc < RC_MAX {
            self.raw.store(cur + 1, Ordering::Relaxed);
        }
    }

    /// Non-atomic decrement; returns `true` when reference count reaches 0 and caller must free.
    #[inline]
    pub fn dec_local(&self) -> bool {
        let cur = self.raw.load(Ordering::Relaxed);
        if RcKind::from_bits((cur >> KIND_SHIFT) as u8) == RcKind::StaticImmortal {
            return false;
        }
        let rc = cur & RC_MAX;
        if rc == RC_MAX {
            return false;
        }
        if rc <= 1 {
            self.raw.store(cur & !RC_MAX, Ordering::Relaxed);
            return true;
        }
        self.raw.store(cur - 1, Ordering::Relaxed);
        false
    }

    /// Atomic increment for `SharedAtomic` and `CapsuleMutexAtomic`.
    #[inline]
    pub fn inc_atomic(&self) {
        let mut cur = self.raw.load(Ordering::Relaxed);
        loop {
            if RcKind::from_bits((cur >> KIND_SHIFT) as u8) == RcKind::StaticImmortal {
                return;
            }
            let rc = cur & RC_MAX;
            if rc == RC_MAX {
                return;
            }
            match self
                .raw
                .compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomic release decrement; acquires fence and returns `true` only for the thread observing `rc == 0`.
    #[inline]
    pub fn dec_atomic(&self) -> bool {
        let mut cur = self.raw.load(Ordering::Relaxed);
        loop {
            if RcKind::from_bits((cur >> KIND_SHIFT) as u8) == RcKind::StaticImmortal {
                return false;
            }
            let rc = cur & RC_MAX;
            if rc == RC_MAX || rc == 0 {
                return false;
            }
            let next = cur - 1;
            match self
                .raw
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => {
                    if rc == 1 {
                        fence(Ordering::Acquire);
                        return true;
                    }
                    return false;
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Optional drop callback invoked by `kolv_rc_drop_local` when `rc` reaches zero.
pub type DropFn = extern "C" fn(*mut core::ffi::c_void);

/// C ABI helper incrementing a non-atomic [`BufHeader`].
///
/// # Safety
/// `hdr` must be either null or point to a live, properly aligned [`BufHeader`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_rc_inc_local(hdr: *mut BufHeader) {
    if !hdr.is_null() {
        // SAFETY: Caller guarantees `hdr` points to a valid live `BufHeader`.
        unsafe { (*hdr).inc_local() };
    }
}

/// C ABI helper decrementing a non-atomic [`BufHeader`], returning `true` when it dropped to zero.
///
/// # Safety
/// `hdr` must be either null or point to a live, properly aligned [`BufHeader`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_rc_dec_local(hdr: *mut BufHeader) -> bool {
    if hdr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `hdr` points to a valid live `BufHeader`.
    unsafe { (*hdr).dec_local() }
}

/// C ABI slow-path drop helper decrementing `hdr` and running `drop_fn(hdr)` on zero.
///
/// # Safety
/// `hdr` must be null or point to a live [`BufHeader`] compatible with `drop_fn`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_rc_drop_local(hdr: *mut BufHeader, drop_fn: Option<DropFn>) {
    if hdr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `hdr` points to a valid `BufHeader`.
    let should_drop = unsafe { (*hdr).dec_local() };
    if should_drop && let Some(f) = drop_fn {
        f(hdr.cast::<core::ffi::c_void>());
    }
}

/// C ABI helper atomically incrementing a shared [`BufHeader`].
///
/// # Safety
/// `hdr` must be null or point to a live, 8-byte aligned [`BufHeader`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_rc_inc_atomic(hdr: *mut BufHeader) {
    if !hdr.is_null() {
        // SAFETY: Caller guarantees `hdr` points to a valid live `BufHeader`.
        unsafe { (*hdr).inc_atomic() };
    }
}

/// C ABI helper atomically decrementing a shared [`BufHeader`], returning `true` when caller owns destruction.
///
/// # Safety
/// `hdr` must be null or point to a live, 8-byte aligned [`BufHeader`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kolv_rc_dec_atomic(hdr: *mut BufHeader) -> bool {
    if hdr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `hdr` points to a valid live `BufHeader`.
    unsafe { (*hdr).dec_atomic() }
}
