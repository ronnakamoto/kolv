#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

CASE_DIR = pathlib.Path(__file__).resolve().parent
KOLV_ROOT = CASE_DIR.parents[2]


def find_rt_core() -> pathlib.Path:
    for p in [
        KOLV_ROOT / "target/release/libkolv_rt_core.a",
        KOLV_ROOT / "target/debug/libkolv_rt_core.a",
    ]:
        if p.is_file():
            return p
    raise FileNotFoundError("libkolv_rt_core.a not found under target/")


def run_timed_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float, str]:
    wall_ms = []
    rss_mb_list = []
    last_out = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        if sys.platform == "darwin":
            res = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
            m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
            rss_bytes = int(m.group(1)) if m else 0
            rss_mb_list.append(rss_bytes / (1024 * 1024))
        else:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            rss_mb_list.append(0.0)
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        last_out = res.stdout.strip()
    return float(statistics.median(wall_ms)), float(max(rss_mb_list)), last_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kolv-bin", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    work = pathlib.Path(tempfile.mkdtemp(prefix="kolv_cs3_"))
    try:
        kolv_src = CASE_DIR / "arena_cli.kolv"
        driver_c = CASE_DIR / "driver.c"
        rust_src = CASE_DIR / "rust_cli.rs"
        py_src = CASE_DIR / "py_cli.py"
        rt_core = find_rt_core()

        kolv_obj = work / "arena_cli.o"
        kolv_bin_out = work / "kolv_cli"
        t0 = time.perf_counter()
        subprocess.run(
            [str(args.kolv_bin), "build", str(kolv_src), "--emit", "obj", "--release", "-o", str(kolv_obj)],
            cwd=KOLV_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess.run(
            ["clang", "-O3", str(driver_c), str(kolv_obj), str(rt_core), "-o", str(kolv_bin_out)],
            capture_output=True,
            text=True,
            check=True,
        )
        kolv_compile_ms = (time.perf_counter() - t0) * 1000.0

        rust_bin_out = work / "rust_cli"
        t1 = time.perf_counter()
        subprocess.run(
            ["rustc", "-O", "--edition", "2024", str(rust_src), "-o", str(rust_bin_out)],
            capture_output=True,
            text=True,
            check=True,
        )
        rust_compile_ms = (time.perf_counter() - t1) * 1000.0

        k_out = subprocess.run([str(kolv_bin_out)], capture_output=True, text=True, check=True).stdout.strip()
        r_out = subprocess.run([str(rust_bin_out)], capture_output=True, text=True, check=True).stdout.strip()
        p_out = subprocess.run([sys.executable, str(py_src)], capture_output=True, text=True, check=True).stdout.strip()
        assert k_out == r_out == p_out, f"mismatch: kolv={k_out!r} rust={r_out!r} py={p_out!r}"

        if args.verify_only:
            print(json.dumps({"case_study": "03_arena_cli", "verified": True, "output": k_out}))
            return

        kolv_ms, kolv_rss, _ = run_timed_cmd([str(kolv_bin_out)], runs=7)
        rust_ms, rust_rss, _ = run_timed_cmd([str(rust_bin_out)], runs=7)
        py_ms, py_rss, _ = run_timed_cmd([sys.executable, str(py_src)], runs=5)

        print(
            json.dumps(
                {
                    "case_study": "03_arena_cli",
                    "pure_python_ms": round(py_ms, 3),
                    "rust_ms": round(rust_ms, 3),
                    "kolv_ms": round(kolv_ms, 3),
                    "pure_python_rss_mb": round(py_rss, 2),
                    "rust_rss_mb": round(rust_rss, 2),
                    "kolv_rss_mb": round(kolv_rss, 2),
                    "kolv_compile_ms": round(kolv_compile_ms, 1),
                    "rust_compile_ms": round(rust_compile_ms, 1),
                    "kolv_loc": len(kolv_src.read_text().splitlines()),
                    "rust_loc": len(rust_src.read_text().splitlines()),
                    "python_loc": len(py_src.read_text().splitlines()),
                    "output": k_out,
                }
            )
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
