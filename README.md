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
- `crates/kolv-cli` — Unified compiler CLI (`kolv run`, `repl`, `build`, `check`, `fmt`, `explain`, `clean`, `test`).
- `benchmarks/compile_scale/` — Synthetic multi-module workspace generator and incremental compile benchmark harness.
- `tests/m1_stress/` — Native execution, COW, Arena, `@fip` TRMC/reuse, parallel `Capsule`, and zero-copy C FFI stress suite.
- `tests/ui/codegen/` — LLVM `noalias`/SIMD auto-vectorization, TPDE-legal IR subset, and WASM Component fixtures.
- `runtime/kolv-rt-core` — Zero-runtime `#![no_std]` C-ABI core (headers, allocator hooks, COW detach, foreign buffer views).
- `runtime/kolv-rt-sched` — Opt-in structured concurrency pool, `Capsule[T]`, `Channel[T]`, and lexical capability handler stacks.
- `stdlib/` — Foundational Kolv libraries (`core`, `collections`, `arena`, `sync`).

## Building & Testing

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
