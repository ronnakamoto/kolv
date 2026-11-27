# Chapter 7: Predictable Fast Paths (`@fip`, `kolv explain`, SIMD `Slice` Loops)

In GC languages, allocation spikes and reference-count traffic stay invisible until tail latency degrades. Kolv makes performance verifiable:

1. **`@fip` ("Fully In-Place") verification:** Annotating an enum transform `@fip` statically proves **zero net heap allocation**. Matching a `take` parameter supplies 1 reuse credit per matched constructor so reconstructing an equal-size variant writes **directly into the freed cell**:
   ```kolv
   enum Tree:
       Leaf(Int)
       Node(Tree, Tree)

   @fip
   fn mirror(take tree: Tree) -> Tree:
       match tree:
           Leaf(v)    => Leaf(v)
           Node(l, r) => Node(mirror(take r), mirror(take l))
   ```
   Creating an alias like `let saved = tree` before `match` drops uniqueness and triggers `E0501` (`ConceptTag::FipAllocation`).
2. **`kolv explain <file> --fn <name>`:** Prints exact Perceus RC operations, reuse sites, DPS slots, and COW detach decisions for any function.
3. **Unboxed `Slice` loops:** `for i in 0..n:` over `in Slice[F64]` / `inout Slice[F64]` carries zero reference counting and lowers to LLVM `noalias` SIMD vector loops.

## Hands-On Exercise (`ch07`)

Diagnose the retaining alias breaking `@fip` and implement a SIMD-friendly `dot_product` over `Slice[F64]` in `docs/tutorial/exercises/ch07_starter.kolv`:

```sh
kolv explain docs/tutorial/exercises/ch07_solution.kolv --fn mirror
kolv learn check ch07 docs/tutorial/exercises/ch07_starter.kolv
kolv learn quiz 07
```
