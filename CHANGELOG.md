# Changelog

All notable changes to Kolv are documented in this file.

## [1.0.0] - 2026-11-27

Kolv 1.0.0 is the initial frozen ABI and formal-verification release spanning milestones M0 through M5.

### Added
- **M0 Formal Core & Machine-Checked Proofs (`proofs/`)**:
  - Lean 4 formalization (`KolvCore`: `Syntax`, `Types`, `TreeBorrows`, `PerceusDPS`, `Concurrency`, and `CheckAxioms`) aligned bit-for-bit with the frozen runtime header and compiler safety model.
  - 30 machine-checked, `sorry`-free theorems covering the 64-bit `BufHeader` layout (`RcKind`, flags, saturating `RC_MAX`), Method Bundle determinism, System Capless `esc fn` capture soundness, second-class borrow non-escape, Tree-Borrows `in`/`inout`/`take` aliasing, Perceus RC balance, `@fip` zero-allocation reuse, DPS zero-temp writes, lexical `defer` ordering, `DRFState`, and `Capsule.lock` COW-detach soundness.
- **Compiler Pipeline (`crates/kolv-*`) & Backends**:
  - Incremental Salsa database (`kolv-db`), lossless CST syntax/recovery parser (`kolv-syntax`), canonical lossless formatter (`kolv-fmt`), HIR with cycle-safety checks (`kolv-hir`), bidirectional typechecker (`kolv-types`), second-class borrow/capability/FIP checker (`kolv-cap`), and SSA MIR with monomorphization, DPS, TRMC, Lobster ownership inference, and Perceus RC/reuse (`kolv-mir`).
  - Dual native backends: fast dev JIT/AOT (`kolv-codegen-cranelift`) and release LLVM + ThinLTO + TPDE-legal subset verifier + Core WASM32 / WASI Preview 2 Component Model (`kolv-codegen-llvm`).
  - Frozen `.ksum` v1 module summary cache & interprocedural RC elision (`kolv-ksum`), ownership diagnostics (`kolv-explain`), incremental LSP (`kolv-lsp`), lockfile package manager (`kolv-pkg`), zero-copy CPython 3.12+/PEP 703 binding generator (`kolv-bindgen-py`), and unified `kolv` CLI (`kolv-cli`).
- **Frozen v1.0.0 ABI, Compatibility Lock & Fuzzing (`docs/abi.md`, `tests/abi_compat/`, `tests/fuzz/`)**:
  - Frozen byte layouts, 64-bit `BufHeader`, `CowBuf`, `ForeignBuf`, `HandlerFrame`, `RawCapsule`, DPS calling conventions, Arrow C Data/Device/Stream (`72`/`80`/`128`/`40` B), DLPack (`8`/`4`/`48`/`64`/`8`/`80` B), `.ksum` 56-byte wire envelope, and `kolv-rt-core` / `kolv-rt-sched` symbol split.
  - ABI & source stability lock suite (`tests/abi_compat/`): C caller linkage against both Cranelift AOT and LLVM staticlibs, golden `.ksum` roundtrip (`tests/abi_compat/golden.ksum`), and 140 Kolv stability programs (90 inline feature cases including 34 JIT golden checks + 50 repository `.kolv` files).
  - Continuous/regression fuzzing and differential backend suite (`tests/fuzz/`): deterministic parser/CST/formatter/`.ksum` mutator, grammar-guided type/safety/MIR/TPDE fuzzer with negative safety corpus, 5-backend differential oracle (Cranelift JIT == Cranelift AOT == LLVM ThinLTO == TPDE check == Core WASM32), Clang ASan/UBSan & TSan sweeps, plus standalone `cargo-fuzz` libFuzzer targets.
- **Release & CI Automation (`.github/workflows/ci.yml`, `.github/workflows/release.yml`)**:
  - Cross-platform CI for Lean 4 proofs, Linux/macOS/Windows workspace & fuzz suites, nightly Rust ASan/TSan runtime checks, and scheduled continuous fuzzing.
  - Tagged release pipeline with full M0–M5 release gate, 5-target archive builds (`x86_64`/`aarch64` Linux, `x86_64`/`aarch64` macOS, `x86_64` Windows), `.vsix` VS Code packaging, `SHA256SUMS.txt`, and SLSA Build Level 3 provenance attestation.

### Changed / Fixed During 1.0.0 Hardening
- **Perceus temporary `SwitchTag` scrutinee lifetimes (`kolv-mir`)**: Prevented premature `RcDecLocal` drops before `SwitchTag` when matching unboxed-variable expressions directly on heap enum/result temporaries; temporary scrutinees now drop immediately after pattern field destructuring in arm blocks.
- **Parser error-recovery termination (`kolv-syntax`)**: Fixed `recover_line` and `recover_to_top_level` zero-progress loops on tokens preceded by newlines and added forward-progress guards across nested recovery loops.
- **Core WASM32 intrinsic & slice codegen (`kolv-codegen-llvm`)**: Added Core WASM32 lowering for math/cast/bit intrinsics (`sqrt`, `.to_f64()`, `.to_f32()`, `.to_int()`, `bit_*`) and typed zero fallbacks; implemented `fn_entry` fixed-view slice header hoisting and Tree-Borrows `!alias.scope` / `!noalias` metadata on `Slice`/`Arrow`/`DlPack` element accesses.

### Verification & Measured Benchmarks (arm64 macOS 25.3.0)
- **M2 Benchmarks (`benchmarks/run_m2.py --verify-outputs --iterations 10 --gate-check`)**:
  - Shootout medians vs C (`clang -O3`) / Rust (`rustc -O3`), all outputs verified: `nbody` 30.2 ms (`1.87x` C, `0.99x` Rust), `fannkuch_redux` 203.5 ms (`0.78x` C, `0.93x` Rust), `binary_trees` 443.6 ms (`1.49x` C, `1.27x` Rust), `spectral_norm` 12.7 ms (`0.71x` C, `0.87x` Rust), `k_nucleotide` 22.1 ms (`1.14x` C, `1.20x` Rust), `mandelbrot` 103.3 ms (`1.01x` C, `1.00x` Rust).
  - Shootout geometric mean: **`1.101x` C** (gate `<= 1.50x`), worst single ratio: **`1.869x` C** (gate `<= 2.00x`).
  - Adversarial medians: `rc_contention` 5.8 ms (`0.04x` C), `deep_graph_arena` 34.7 ms (`0.98x` C, `0` inner allocs), `ast_rewrite_fip` 47.2 ms (`0.17x` C, `0` inner allocs).
  - 100k LOC compile scale (`201` files, `100,411` LOC): cold Cranelift dev `0.51s`, incremental single-leaf `0.035s` (`200` cache hits, `1` miss), cold LLVM ThinLTO `1.62s`.
- **M4 Python & CLI Case Studies (`benchmarks/case_studies/run_m4.py --verify-only`)**: Verified exact parity across Arrow ETL (`272972672.9490583`), DLPack tensor normalization/stencil (`232245.34674567427`), and Arena/`@fip` CLI (`walk=12499750000 fip=9666887696 live=0`). See [`benchmarks/case_studies/RESULTS.md`](benchmarks/case_studies/RESULTS.md) for measured 1T/4T wall times and RSS comparisons.
- **Pedagogy & Curriculum (`kolv learn verify-all`)**: Verified 8 chapters, 8 solutions (6 runnable `@test` suites), 14 bug fixtures, and 16 quiz questions; pilot cohort telemetry fixture (`tests/pedagogy/sample_telemetry_report.json`) summarizes 12 participants with 4.31h median completion and 89.6% quiz accuracy.
