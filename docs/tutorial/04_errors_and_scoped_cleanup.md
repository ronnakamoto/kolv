# Chapter 4: Errors Without Exceptions (`Option`, `Result`, `?`, `match`, `defer`/`with`)

Python uses exceptions for both recoverable I/O failures and control flow, relying on `try/except/finally` and `with` context managers while a tracing GC frees objects lazily. Kolv separates **explicit data-level failures** from **deterministic lexical cleanup**:

1. **`Option[T]` (`Some(v)` | `None`) and `Result[T, E]` (`Ok(v)` | `Err(e)`):** Recoverable errors live in return types—never hidden unwinding paths.
2. **Propagation operator `?`:** Forgetting `?` or `match` triggers `E0220` (`ConceptTag::ResourceCleanup`), with an automatic quick-fix inserting `?`.
3. **Exhaustive `match`:** Omitting an enum variant triggers `E0212` with a FixIt generating the missing branch.
4. **Deterministic `with` / `defer` vs. Perceus RC:** Memory is reclaimed eagerly by Perceus the moment a value has zero remaining uses; `with` and `defer` guarantee OS handles (files, sockets, locks) flush/close deterministically on every early `?` return.

```kolv
fn write_record(path: in Str, bytes: in Slice[U8]) -> Result[(), IoError]:
    with file = File.create(path)?:
        defer file.flush()?
        file.write_all(bytes)?
    return Ok(())
```

## Hands-On Exercise (`ch04`)

Implement safe parsing helpers using `Result`/`Option`, exhaustive `match`, and `?` propagation in `docs/tutorial/exercises/ch04_starter.kolv`:

```sh
kolv learn check ch04 docs/tutorial/exercises/ch04_starter.kolv
kolv learn quiz 04
```
