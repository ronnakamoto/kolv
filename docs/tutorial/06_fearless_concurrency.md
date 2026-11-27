# Chapter 6: Fearless Concurrency (`parallel.scope`, `take`, `Shared[T]`, `Capsule[T]`)

Python threads share arbitrary mutable objects under a GIL (or risk subtle data races in free-threaded builds). Kolv enforces **compile-time race freedom** over `parallel.scope`:

1. **Read-only borrows (`in`) share cleanly:** Tasks inside `parallel.scope` can inspect disjoint `Slice` segments concurrently without copying.
2. **Exclusive `inout` or mutable captures across tasks fail (`E0601`):** Kolv rejects unsynchronized mutable sharing across forks (`ConceptTag::CapsuleDetach`).
3. **Owned transfer (`take`):** Move a unique buffer into one task with zero contention.
4. **Synchronized shared state (`Shared[Capsule[T]]`):** Wrap mutable shared caches or counters in `Capsule[T]` and access them exclusively inside `.lock(|m: inout T| ...)`.

## Avoiding `Capsule` Detach Overhead (`N0601`)

Returning an interior mutable COW container by value from `.lock(...)` forces a `DetachOnReturn` shallow copy (`N0601`). Keep `.lock` returns cheap by either:
- Returning unboxed scalars (`Int`, `F64`, `Bool`), **or**
- Removing/taking ownership uniquely inside the lock before returning.

```kolv
fn bump_counter(cap: in Shared[Capsule[Map[Str, Int]]], key: in Str) -> Int:
    return cap.lock(|m: inout Map[Str, Int]|
        let next = m.entry(key, default: 0) + 1
        m[key] = next
        return next  # Unboxed Int: zero COW detach
    )
```

## Hands-On Exercise (`ch06`)

Replace an unsafe shared map mutation with `Shared[Capsule[...]]` returning an unboxed count in `docs/tutorial/exercises/ch06_starter.kolv`:

```sh
kolv learn check ch06 docs/tutorial/exercises/ch06_starter.kolv
kolv learn quiz 06
```
