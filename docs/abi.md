# Kolv Binary & Runtime ABI Specification (v1.0.0)

**Status:** Frozen (`v1.0.0`, ABI version `1`)
**Machine-Verified Anchor:** [`proofs/KolvCore/Syntax.lean`](../proofs/KolvCore/Syntax.lean) and [`tests/abi_compat/`](../tests/abi_compat/layout_checks.rs)

Any change to the struct layouts, bitfield encodings, calling conventions, runtime symbols, or `.ksum` wire envelope defined below requires a major ABI version bump (`2.0.0`).

---

## 1. Target Data Model

- Pointer width: 64-bit little-endian (`aarch64`, `x86_64`) and 32-bit little-endian (`wasm32`).
- Scalar sizes and alignments:
  - `()` (`Unit`): size `0`, align `1`
  - `Bool`, `I8`, `U8`: size `1`, align `1`
  - `I16`, `U16`: size `2`, align `2`
  - `I32`, `U32`, `F32`: size `4`, align `4`
  - `Int` (`I64`), `U64`, `F64`: size `8`, align `8`
- Heap-boxed user `struct` cell (`#[repr(C)]` field order):
  - Byte `0..8`: `BufHeader` (`u64`)
  - Byte `8 + idx * 8`: field slot `idx` (8-byte pointer/scalar slot per field; total size `8 + fields.len() * 8`)
- Heap-boxed `enum` ADT cell (uniform across variants for `@fip` in-place reuse):
  - Byte `0..8`: `BufHeader` (`u64`)
  - Byte `8..16`: discriminant `tag` (`i64`, `0..variants.len()`)
  - Byte `16 + idx * 8`: variant payload field slot `idx`
  - Total cell size: `16 + max_variant_fields * 8`

---

## 2. 64-bit `BufHeader` Object Header Layout

Reserved 64-bit reference-counted buffer header (`size = 8`, `align = 8`, `#[repr(C, align(8))]`):

| Bits      | Width | Field    | Encoding |
|-----------|-------|----------|----------|
| `[63:62]` | 2     | `RcKind` | `0` = `LocalNonAtomic`, `1` = `SharedAtomic`, `2` = `CapsuleMutexAtomic`, `3` = `StaticImmortal` |
| `[61:56]` | 6     | `flags`  | Bit `0` (`1 << 0`): `FLAG_FOREIGN`, Bit `1` (`1 << 1`): `FLAG_COW_SHARED` |
| `[55:0]`  | 56    | `rc`     | Reference count (`RC_MAX = (1 << 56) - 1`, saturating; `StaticImmortal` ignores inc/dec) |

Invariants (machine-checked in Lean 4 [`KolvCore/Syntax.lean`](../proofs/KolvCore/Syntax.lean)):
- `rc == 0` / decrements never free or mutate `RcKind::StaticImmortal` buffers.
- `rc == RC_MAX` saturates cleanly instead of overflowing into `flags` or `RcKind`.
- Uniqueness predicate (`CowBuf` in-place mutation fast path and Perceus `Reset`/`Reuse`): `!is_immortal() && rc == 1`.

---

## 3. `CowBuf`, `ForeignBuf`, `HandlerFrame`, and `RawCapsule`

All core runtime structures use `#[repr(C)]` with natural alignment:

### `CowBuf` (`size = 24`, `align = 8`)
- Offset `0`: `header: BufHeader` (`8` bytes)
- Offset `8`: `len: usize` (`8` bytes on 64-bit)
- Offset `16`: `cap: usize` (`8` bytes on 64-bit)
- Inline element payload starts at `payload_offset = align_up(24, max(elem_align, 8))`.
  - Total buffer allocation: `payload_offset + cap * elem_size`, aligned to `max(elem_align, 8)`.
- `kolv_cow_detach_if_shared`: mutates in place if `!is_immortal() && rc == 1`; otherwise allocates a unique `LocalNonAtomic` clone, decrements the prior owner, and returns the unique pointer.

### `ForeignBuf` (`size = 40`, `align = 8`)
- Offset `0`: `header: BufHeader` (`RcKind::SharedAtomic`, `FLAG_FOREIGN`, `rc = 1`)
- Offset `8`: `data: *mut u8`
- Offset `16`: `len: usize`
- Offset `24`: `deleter: Option<extern "C" fn(*mut c_void, *mut u8, usize)>`
- Offset `32`: `deleter_ctx: *mut c_void`

### `HandlerFrame` (`size = 16`, `align = 8`)
- Offset `0`: `tag: u64` (handler identity tag)
- Offset `8`: `ctx: *mut c_void` (lexically scoped capability context pointer)

### `RawCapsule` (`#[repr(C)]`)
- Stores `header: BufHeader` (`RcKind::CapsuleMutexAtomic`, `rc = 1`), `mutex: RawMutex`, and `payload_size: usize`, followed by inline payload aligned to `max(payload_align, align_of::<RawCapsule>())`.

---

## 4. Calling Convention, Ownership Modes, DPS, and `@fip`

- `in` parameters: immutable borrow; passed by value for scalars (`<= 16` bytes) or read-only pointer (`readonly`, `nofree`, zero caller/callee RC ops across borrowed calls).
- `inout` parameters: exclusive mutable borrow; passed as `*mut T` / container handle (`noalias`), mutating in place across field/element projections without cloning.
- `take` parameters: ownership transfer at the call boundary with zero caller RC increment.
- Destination-Passing Style (`DestOut`): functions returning `struct` values with layout size `> 16` bytes append a trailing `*mut T` destination pointer parameter and return `void` (`()`).
- `@fip` (Functional In-Place): functions annotated `@fip` pass compile-time `Reset`/`Reuse` credit checking and lower to `0` net heap allocations (`alloc.struct = 0`, `alloc.enum = 0`) when invoked with unique `take` cells.

---

## 5. Zero-Copy Interop ABI (Arrow & DLPack)

Exact C-ABI struct sizes and key field offsets enforced by `tests/abi_compat/`:
- Arrow C Data / Device / Stream (`kolv-rt-core::abi_interop`):
  - `ArrowSchema`: `72` bytes (`align = 8`)
  - `ArrowArray`: `80` bytes (`align = 8`)
  - `ArrowDeviceArray`: `128` bytes (`device_id` @ `80`, `device_type` @ `88`, `sync_event` @ `96`)
  - `ArrowArrayStream`: `40` bytes (`align = 8`)
- DLPack v0.8 / v1.0 (`kolv-rt-core::abi_interop`):
  - `DLDevice`: `8` bytes
  - `DLDataType`: `4` bytes
  - `DLTensor`: `48` bytes
  - `DLManagedTensor`: `64` bytes
  - `DLPackVersion`: `8` bytes
  - `DLManagedTensorVersioned`: `80` bytes (`dl_tensor` @ `32`)

---

## 6. Versioned `.ksum` Module Summary Wire Format (`v1`)

Header envelope (`HEADER_BYTES_LEN = 56` bytes, little-endian), followed by deterministic `bincode`-serialized `KsumFile`:

| Offset | Size | Field | Frozen v1.0 Value / Constraint |
|--------|------|-------|-------------------------------|
| `0..4` | `4` | `magic` | `"KSUM"` (`[0x4B, 0x53, 0x55, 0x4D]`) |
| `4..6` | `2` | `format_version` | `1` (`u16` LE) |
| `6..8` | `2` | `abi_version` | `1` (`u16` LE) |
| `8..40` | `32` | `source_digest` | SHA-256 of canonical module source |
| `40..48` | `8` | `interface_hash` | 64-bit FNV/canonical exported signature digest |
| `48..56` | `8` | `summary_hash` | 64-bit safety/RC summary digest |

Backward compatibility is locked against [`tests/abi_compat/golden.ksum`](../tests/abi_compat/golden.ksum) and malformed/mismatched headers fail cleanly with diagnostic `E0801`.

---

## 7. Runtime Symbol Split (`kolv-rt-core` vs `kolv-rt-sched`)

- **`kolv-rt-core`** (`#![no_std]`, zero threads, zero event loop, C/FFI/WASM safe):
  - Allocator & telemetry: `kolv_alloc`, `kolv_realloc`, `kolv_free`, `kolv_set_allocator`, `kolv_alloc_count`, `kolv_free_count`, `kolv_reset_alloc_count`
  - Reference counting: `kolv_rc_inc_local`, `kolv_rc_dec_local`, `kolv_rc_drop_local`, `kolv_rc_inc_atomic`, `kolv_rc_dec_atomic`
  - Copy-on-Write storage: `kolv_cow_alloc`, `kolv_cow_detach_if_shared`, `kolv_cow_free`
  - Foreign buffers: `kolv_foreign_buf_new`, `kolv_foreign_buf_retain`, `kolv_foreign_buf_release`
  - Panic hook: `kolv_panic`, `kolv_set_panic_hook`
  - Pure compute and core FFI modules never link scheduler or mutex symbols (`kolv_handler_*`, `kolv_capsule_*`).
- **`kolv-rt-sched`** (linked when using concurrency, `Capsule[T]`, `Channel[T]`, HTTP, or lexical handlers):
  - `kolv_capsule_raw_new`, `kolv_capsule_raw_lock`, `kolv_capsule_raw_unlock`, `kolv_capsule_raw_free`
  - `kolv_handler_push`, `kolv_handler_pop`, `kolv_handler_lookup`
