# Chapter 2: Value Semantics vs. Python Aliasing

In Python, `b = a` copies a *reference* to the same mutable list object:

```python
a = [1, 2]
b = a
b.append(3)
assert len(a) == 3  # Python mutates `a` through `b`!
```

**Kolv deliberately rejects this hidden aliasing model.** Every binding behaves as an independent value (**Mutable Value Semantics**). Reassigning `var b = a` creates an independent value logically decoupled from `a`—backed at runtime by Copy-on-Write (COW) refcounts so copies stay O(1) until one side mutates.

## Why It Matters

Look at this Kolv function:

```kolv
fn alias_trap() -> Int:
    var a = [1, 2]
    var b = a
    b.push(3)       # Detaches `b` cleanly; `a` still has length 2!
    return a.len()  # Returns 2, NOT 3!
```

When the compiler spots `var b = a`, mutates `b`, and later reads unmodified `a`, `kolv check` and `kolv lsp` emit teaching hint `N0301` (`ConceptTag::ValueSemanticsAlias`) explaining that `b` is an independent value copy of `a`.

## Predict Before Running

Predict what `a.len()` and `b.len()` equal after:
```kolv
var a = [10, 20]
var b = a
b[0] = 99
```
Answer: `a[0]` remains `10` (`a.len() == 2`), while `b[0]` becomes `99`.

## Hands-On Exercise (`ch02`)

Open `docs/tutorial/exercises/ch02_starter.kolv` and implement `fork_snapshot` so you intentionally keep a clean snapshot in `baseline` while mutating `staged`, asserting both differ deterministically:

```sh
kolv learn check ch02 docs/tutorial/exercises/ch02_starter.kolv
kolv learn quiz 02
```
