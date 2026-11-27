# Kolv Binary & Runtime ABI Specification

**Status:** Frozen (v1 M0/M1 Core ABI Layout)

## 1. Target Data Model

- Pointer width: 64-bit little-endian (`aarch64`, `x86_64`) and 32-bit little-endian (`wasm32`).
- Primitive alignments:
  - `Int` / `I64` / `U64`: size 8, align 8
  - `F64`: size 8, align 8
  - `F32` / `I32` / `U32`: size 4, align 4
  - `I16` / `U16`: size 2, align 2
  - `Bool` / `I8` / `U8`: size 1, align 1
- Value structs use C-compatible aligned layout (`Layout::from_size_align`).

## 2. 64-bit `BufHeader` Object Header Layout

Reserved 64-bit reference-counted buffer header (`size = 8`, `align = 8`, `#[repr(C, align(8))]`):

| Bits      | Width | Field     | Encoding |
|-----------|-------|-----------|----------|
| `[63:62]` | 2     | `RcKind`  | `0` = `LocalNonAtomic`, `1` = `SharedAtomic`, `2` = `CapsuleMutexAtomic`, `3` = `StaticImmortal` |
| `[61:56]` | 6     | `flags`   | Bit 0 (`1 << 0`): `FLAG_FOREIGN`, Bit 1 (`1 << 1`): `FLAG_COW_SHARED` |
| `[55:0]`  | 56    | `rc`      | Reference count (`RC_MAX = (1 << 56) - 1`, saturating; `StaticImmortal` ignores inc/dec) |

Invariants:
- `rc == 0` never triggers double-free on immortal buffers (`RcKind::StaticImmortal`).
- `rc == RC_MAX` saturates cleanly instead of overflowing.
- Uniqueness predicate: `!is_immortal() && rc == 1`.

## 3. `CowBuf` & `ForeignBuf` Backing Storage

- `CowBuf` (`#[repr(C, align(8))]`, `size = 24`, `align = 8`):
  ```c
  struct KolvCowBuf {
      uint64_t header; // BufHeader
      size_t   len;
      size_t   cap;
      // Payload starts at align_up(sizeof(KolvCowBuf), max(elem_align, 8))
  };
  ```
- Stack representation of `Vec[T]` / `Str` (heap mode): `{ ptr: *mut CowBuf, len: usize, cap: usize }`.
- Mutation fast path checks `kolv_cow_detach_if_shared`: if `!is_immortal() && rc == 1`, mutates in place with zero allocation; otherwise allocates a fresh unique `LocalNonAtomic` buffer and decrements the previous owner.
- `ForeignBuf` wraps zero-copy external buffers (C / Arrow / DLPack) with atomic retain/release (`RcKind::SharedAtomic`, `FLAG_FOREIGN`) and custom `deleter(ctx, data, len)`.

## 4. C ABI Calling Convention & Symbol Boundary

- `in` parameters: passed by value when scalar or small struct (`<= 16` bytes), or immutable borrowed pointer (`readonly nofree`) with zero caller/callee RC ops.
- `inout` parameters: passed as exclusive `*mut T` (`noalias`), zero COW clone across projections.
- `take` parameters: ownership transferred directly without caller refcount increment.
- DPS large struct returns (`> 16` bytes): appended `*mut T` destination pointer parameter (`ParamOwnership::DestOut`).

### Symbol Split (`kolv-rt-core` vs `kolv-rt-sched`)

- **`kolv-rt-core`** (`#![no_std]`, zero threads, zero event loop, pure compute/FFI/WASM safe):
  - `kolv_alloc`, `kolv_realloc`, `kolv_free`, `kolv_set_allocator`, `kolv_alloc_count`, `kolv_free_count`, `kolv_reset_alloc_count`
  - `kolv_rc_inc_local`, `kolv_rc_dec_local`, `kolv_rc_drop_local`, `kolv_rc_inc_atomic`, `kolv_rc_dec_atomic`
  - `kolv_cow_alloc`, `kolv_cow_detach_if_shared`, `kolv_cow_free`
  - `kolv_panic`, `kolv_set_panic_hook`
  - `kolv_foreign_buf_new`, `kolv_foreign_buf_retain`, `kolv_foreign_buf_release`
- **`kolv-rt-sched`** (linked only for binaries using `parallel`, `Capsule`, `Channel`, or lexical handlers):
  - `kolv_capsule_raw_new`, `kolv_capsule_raw_lock`, `kolv_capsule_raw_unlock`, `kolv_capsule_raw_free`
  - `kolv_handler_push`, `kolv_handler_pop`, `kolv_handler_lookup`
