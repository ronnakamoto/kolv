# Chapter 8: Capstone ETL / CLI Tool

This capstone ties together everything from Chapters 1–7 into a tested, zero-allocation CLI parser and ETL payload validator:

- **Enforced boundaries (`Ch 1`):** Explicit parameter/return contracts with local type inference inside functions.
- **Value semantics & `in` slices (`Ch 2–3`):** Zero-copy `in Slice[U8]` reads via `.as_bytes()` for HTTP headers and JSON bytes.
- **Explicit error codes & tests (`Ch 4, 8`):** Exhaustive integer/tag status mapping plus `@test` assertions run via `kolv test`.
- **Zero-allocation fast path (`Ch 7`):** `reset_alloc_count()` + `alloc_count()` verifying that parsing HTTP status codes and counting JSON digits allocates zero bytes on the heap.

## Tasks (`docs/tutorial/exercises/ch08_starter.kolv`)

1. Implement `extract_http_status(raw: in Slice[U8]) -> Int` parsing HTTP/1.1 response status codes (returning `-1` on invalid lines).
2. Implement `sum_ascii_digits(bytes: in Slice[U8]) -> Int` extracting and summing numeric status/count totals without allocation.
3. Verify your solution compiles, runs `@test` checks under zero heap allocation, and passes:

```sh
kolv learn check ch08 docs/tutorial/exercises/ch08_starter.kolv
kolv learn quiz 08
```
