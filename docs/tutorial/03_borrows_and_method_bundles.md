# Chapter 3: `in` / `inout` / `take` & Method Bundles

Python passes object references everywhere and lets callers discover shared mutations at runtime. Kolv makes every parameter's authority explicit at the boundary with three call-scoped passing modes—with **zero lifetime annotations (`'a`)**:

| Mode | Call Authority | Runtime Cost |
|---|---|---|
| `in` (default) | Read-only shared borrow scoped to call | Zero-copy read, cannot escape (`E0303`) |
| `inout` | Exclusive mutable borrow scoped to call | In-place mutation without COW clone (`E0302` if missing, `E0305` if overlapping) |
| `take` | Consumes ownership from caller (`take x`) | Transfers unique refcount for in-place reuse; reading `x` afterward triggers `E0304` |

## Method Bundles

Method bundles let a single projection expression adapt automatically to read, mutate, or consume contexts:

```kolv
bundle Vec[T].at(idx: Int):
    in    -> in T
    inout -> inout T
    take  -> T

fn append_metric(table: inout Map[Str, Vec[F64]], key: in Str, val: F64):
    table.entry(key, default: Vec.new()).push(val)
```

Notice `table.entry(...).push(val)` mutates nested containers **directly in place** through `inout` projection—no intermediate copy, no borrow-checker lifetime variables.

## Rules of Thumb

- Reach for `in` when reading large `Slice`s, `Str`s, or `Vec`s.
- Use `inout` when the caller expects in-place updates (and pass `inout` explicitly at call sites if a parameter requires it, or mutate indexed slots directly).
- Use `take` when transferring ownership into a data structure, thread/task, or `@fip` reuse path.

## Hands-On Exercise (`ch03`)

Fix parameter passing modes in `docs/tutorial/exercises/ch03_starter.kolv` so in-place element scaling and slice summation pass all tests with `inout` and `in`:

```sh
kolv learn check ch03 docs/tutorial/exercises/ch03_starter.kolv
kolv learn quiz 03
```
