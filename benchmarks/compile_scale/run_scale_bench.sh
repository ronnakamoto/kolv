#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
KOLV_BIN="${ROOT_DIR}/target/release/kolv"

if [[ ! -x "${KOLV_BIN}" ]]; then
    (cd "${ROOT_DIR}" && cargo build --release -p kolv-cli)
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

python3 "${ROOT_DIR}/benchmarks/compile_scale/generate.py" \
    --out "${WORK_DIR}/ws" \
    --loc 100000

echo "=== 100k LOC Compile-Scale Benchmark ==="
python3 - "${KOLV_BIN}" "${WORK_DIR}" <<'PY'
import pathlib, shutil, subprocess, sys, time

kolv_bin = sys.argv[1]
work_dir = pathlib.Path(sys.argv[2])
ws = work_dir / "ws"
mods = sorted(ws.glob("mod_*.kolv"))

def measure(args):
    t0 = time.perf_counter()
    res = subprocess.run([kolv_bin] + args, cwd=work_dir, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        sys.stderr.write(res.stderr + res.stdout)
        sys.exit(res.returncode)
    return dt, res.stdout

t_dev, _ = measure(["build", "--emit=obj", str(ws)])
print(f"Cold Cranelift dev (--emit=obj):      {t_dev:.3f}s")

mods[-1].write_text(mods[-1].read_text() + "\nfn _inc_touch() -> Int:\n    return 7\n")
t_inc, inc_out = measure(["build", "--emit=obj", "--explain-cache", str(ws)])
hits = sum(1 for ln in inc_out.splitlines() if "hit=true" in ln)
misses = sum(1 for ln in inc_out.splitlines() if "hit=false" in ln)
print(f"Incremental leaf dev (--emit=obj):    {t_inc:.3f}s (hits={hits}, misses={misses})")

subprocess.run([kolv_bin, "clean"], cwd=work_dir, check=True, capture_output=True)
shutil.rmtree(work_dir / ".kolv", ignore_errors=True)
t_rel, _ = measure(["build", "--release", "--emit=bc", str(ws)])
print(f"Cold LLVM ThinLTO rel (--emit=bc):    {t_rel:.3f}s")
PY
