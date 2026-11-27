#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${1:-/tmp/kolv_100k_bench}"
TARGET_LOC="${2:-100000}"

rm -rf "$OUT_DIR"
python3 "$ROOT_DIR/benchmarks/compile_scale/generate.py" --loc "$TARGET_LOC" --out "$OUT_DIR"

CLI_BIN="$ROOT_DIR/target/release/kolv"
if [[ ! -x "$CLI_BIN" ]]; then
  cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" -p kolv-cli
fi

echo "== Cold build (.ksum + CGU cache) =="
time "$CLI_BIN" build --emit=ksum --explain-cache "$OUT_DIR"

echo "== Incremental build after leaf body edit =="
python3 - <<PY
from pathlib import Path
leaf = Path("$OUT_DIR/mod_000.kolv")
txt = leaf.read_text()
txt = txt.replace("return acc", "return acc + 0", 1)
leaf.write_text(txt)
PY
time "$CLI_BIN" build --emit=ksum --explain-cache "$OUT_DIR"
