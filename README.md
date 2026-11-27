# Kolv

A statically typed, AOT-compiled programming language built on Mutable Value Semantics (MVS), second-class call-scoped borrows, acyclic Perceus reference counting, and zero-overhead lexical capability handlers.

## Architecture

- `crates/kolv-span` — Source positions, UTF-8 line/column mapping, and identifier interning.
- `crates/kolv-diag` — Structured compiler diagnostics, concept tags, and machine-applicable quick-fixes.
- `crates/kolv-db` — Incremental red-green query database backing CLI and IDE tooling.
- `crates/kolv-syntax` — Indentation-sensitive lexer, lossless CST/AST, and recovery parser.
- `crates/kolv-fmt` — Canonical lossless CST formatter (`kolv fmt`).
- `crates/kolv-hir` — Arena-indexed HIR, Method Bundle desugaring, and acyclic ADT verification.
- `crates/kolv-types` — Bidirectional local typechecker, trait coherence, and match exhaustiveness.
- `crates/kolv-cap` — Second-class borrow exclusivity, System Capless captures, `Capsule` detach analysis, and `@fip` verification.
- `crates/kolv-mir` — Typed SSA MIR, monomorphization, DPS, TRMC, Lobster ownership inference, Perceus RC/reuse, and structural verifier.
- `crates/kolv-codegen-cranelift` — Native Cranelift MIR codegen backend emitting AOT object files and JIT executables.
- `crates/kolv-codegen-llvm` — LLVM + ThinLTO release backend, TPDE-legal subset verifier, and WebAssembly/WIT Component backend.
- `crates/kolv-ksum` — Versioned `.ksum` binary module summaries, interprocedural RC elision metadata, and content-addressed CGU cache.
- `crates/kolv-explain` — Machine- and human-readable ownership, RC, `@fip`, DPS, TRMC, and `Capsule` detach diagnostics (`kolv explain`).
- `crates/kolv-lsp` — Incremental LSP server (`kolv lsp`) backed by `kolv-db` with quick-fixes, explain hovers, and inlay hints.
- `crates/kolv-pkg` — Package manifest (`kolv.toml`), deterministic SHA-256 `kolv.lock`, offline vendoring, layered DAG workspace builder, and parallel `@test` runner.
- `crates/kolv-bindgen-py` — CPython 3.12+ / PEP 703 (`Py_MOD_GIL_NOT_USED`) native extension generator, zero-copy `Py_buffer`/Arrow/DLPack capsule wrappers, `.pyi` type stubs, and PEP 427 `.whl` packager (`kolv bind python`).
- `crates/kolv-cli` — Unified compiler CLI (`kolv new`, `add`, `pkg`, `bind`, `test`, `learn`, `run`, `repl`, `build`, `check`, `fmt`, `explain`, `lsp`, `clean`).
- `docs/tutorial/` — Eight-chapter Python-to-Kolv curriculum with runnable starter/solution exercises, intentional-mistake fixtures, and an Ownership & Value-Semantics Inventory quiz manifest (`curriculum.json`), driven by `kolv learn`.
- `editors/vscode/` — Thin VS Code extension with TextMate grammar and LSP integration.
- `examples/http_json_cli/` — Standalone Kolv CLI example covering argument handling, HTTP status parsing, and RFC 8259 JSON root validation.
- `benchmarks/shootout/` — Rules-aligned Computer Language Benchmarks Game corpus (`nbody`, `fannkuch_redux`, `binary_trees`, `spectral_norm`, `k_nucleotide`, `mandelbrot`).
- `benchmarks/adversarial/` — Ownership, memory, and latency adversarial benchmarks (`rc_contention`, `deep_graph_arena`, `ast_rewrite_fip`).
- `benchmarks/compile_scale/` — Synthetic multi-module workspace generator and 100k LOC incremental compile benchmark harness.
- `benchmarks/run_m2.py` — Reproducible M2 benchmark and gate verifier (`kolv` ThinLTO vs C `-O3` vs Rust `-O3`).
- `benchmarks/case_studies/` — Real-world Arrow ETL, DLPack tensor normalization/stencil, and Arena/`@fip` CLI case studies (`run_m4.py`, `RESULTS.md`).
- `tests/py_interop/` — End-to-end `pytest` interop suite verifying zero-copy `Py_buffer`, Arrow C Data/Device/Stream, DLPack transfers, PEP 703 slots, and multi-threaded zero-leak stress runs.
- `tests/lsp_e2e/` — JSON-RPC stdio end-to-end LSP tests and incremental latency benchmark.
- `tests/pedagogy/` — Onboarding study protocol, pilot cohort telemetry fixture (`sample_telemetry_report.json`), and end-to-end `kolv learn` verification suite.
- `tests/m1_stress/` — Native execution, COW, Arena, `@fip` TRMC/reuse, parallel `Capsule`, and zero-copy C FFI stress suite.
- `tests/abi_compat/` — Frozen v1.0.0 ABI layout/C-caller interoperability checks, golden `.ksum` roundtrip fixture, and 140-program source stability suite.
- `tests/fuzz/` — Deterministic parser/CST/formatter/`.ksum` fuzzer, grammar-guided type/safety/MIR fuzzer, 5-backend differential oracle, Clang ASan/UBSan & TSan sweeps, and `cargo-fuzz` targets.
- `tests/ui/codegen/` — LLVM `noalias`/SIMD auto-vectorization, TPDE-legal IR subset, and WASM Component fixtures.
- `proofs/` — Lean 4 machine-checked M0 formalization (`KolvCore`) and axiom audit executable (`lake exe check_axioms`).
- `docs/abi.md` — Frozen v1.0.0 binary layout, calling convention, interop struct sizes, `.ksum` wire format, and runtime symbol split specification.
- `CHANGELOG.md` — Kolv 1.0.0 release summary and benchmark verification record.
- `runtime/kolv-rt-core` — Zero-runtime `#![no_std]` C-ABI core (headers, allocator hooks, COW detach, foreign buffer views, Arrow C Data/Device & DLPack ABI structs).
- `runtime/kolv-rt-sched` — Opt-in structured concurrency pool, `Capsule[T]`, `Channel[T]`, HTTP/1.1 client, and lexical capability handler stacks.
- `stdlib/` — Foundational Kolv v1 libraries (`core`, `collections`, `arena`, `sync`, `io`, `json`, `http`, `cli`, `testing`, `ffi`, `arrow_c`, `dlpack`).

## Building & Testing

```sh
cd proofs && lake build && lake env lean --run KolvCore/CheckAxioms.lean && lake exe check_axioms
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --test m1_stress --test abi_compat --test lsp_e2e --test pedagogy --test fuzz_parser --test fuzz_typecheck --test diff_backends
cargo run --release -p kolv-cli -- learn verify-all
python3 -m pytest -v tests/py_interop/
python3 benchmarks/run_m2.py --verify-outputs --iterations 10 --gate-check
python3 benchmarks/case_studies/run_m4.py --verify-only
```

## Learning Kolv

```sh
kolv learn list                                        # browse the 8-chapter curriculum
kolv learn check ch02 docs/tutorial/exercises/ch02_starter.kolv
kolv learn quiz 02
kolv learn report <logs_dir> --format markdown          # aggregate opt-in local telemetry
```

Telemetry is strictly local and opt-in: `kolv learn` only writes event logs when `--log-dir` is passed, and never makes network calls.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
