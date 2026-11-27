# Kolv

A statically typed, AOT-compiled programming language built on Mutable Value Semantics (MVS), second-class call-scoped borrows, acyclic Perceus reference counting, and zero-overhead lexical capability handlers.

## Architecture

- `crates/kolv-span` — Source positions, UTF-8 line/column mapping, and identifier interning.
- `crates/kolv-diag` — Structured compiler diagnostics, concept tags, and machine-applicable quick-fixes.
- `crates/kolv-db` — Incremental red-green query database backing CLI and IDE tooling.

## Building & Testing

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
