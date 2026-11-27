# Kolv Binary & Runtime ABI Specification

**Status:** Draft (M0 formalization target; to be frozen before any binary distribution)

## 1. Target Data Model

- Pointer width: 64-bit little-endian (`aarch64`, `x86_64`) and 32-bit little-endian (`wasm32`).
- Primitive alignments: `Int` (`i64`, align 8), `F64` (`f64`, align 8), `F32` (`f32`, align 4), `Bool` (`u8`, align 1).
- Value structs use C-compatible layout ordered by field alignment descending (to be finalized in M0).

## 2. Object Header Layout

Reserved 64-bit reference-counted buffer header for acyclic heap nodes, COW containers, `Shared[T]`, and `Capsule[T]`:

- `RcKind` discriminator (`LocalNonAtomic`, `SharedAtomic`, `CapsuleMutexAtomic`, `StaticImmortal`)
- Drop / tag flags
- Reference count slot

Exact bit-widths and saturation rules will be frozen together with the mechanized soundness proof in M0.

## 3. COW Buffer Header

Standard backing storage header for `Str`, `Vec[T]`, and `Map[K, V]`:

- Stack representation: `{ ptr: *mut BufHeader, len: usize, cap: usize }`.
- Uniqueness check (`rc == 1`) enables in-place mutation through second-class `inout` projections.

## 4. C ABI & Calling Convention

- `in` parameters: passed by value when scalar/small struct (`<= 2` registers) or immutable pointer (`readonly nofree`).
- `inout` parameters: passed as exclusive `*mut T` pointer (`noalias`).
- `take` parameters: ownership transferred directly without callee refcount bump.
- `Result[T, E]` / `Option[T]`: tagged discriminant layout.

## 5. WASM Component Boundary

Pure Kolv libraries compile without scheduler dependencies and export typed WIT interfaces over the Canonical ABI.
