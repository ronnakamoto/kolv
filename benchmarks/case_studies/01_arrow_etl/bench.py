#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
import pathlib
import resource
import shutil
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
import numpy as np

CASE_DIR = pathlib.Path(__file__).resolve().parent
KOLV_ROOT = CASE_DIR.parents[2]
BATCHES = 16
ROWS_PER_BATCH = 65_536
MIN_PRICE = 50.0


class _ArrowCapsuleWrap:
    def __init__(self, ext, arr: np.ndarray) -> None:
        self._ext = ext
        self._arr = arr

    def __arrow_c_array__(self, requested_schema=None):
        return (None, self._ext._kolv_export_arrow_f64(self._arr))


def build_kolv_ext(kolv_bin: pathlib.Path, out_dir: pathlib.Path) -> tuple[float, object]:
    src = CASE_DIR / "etl_kernel.kolv"
    t0 = time.perf_counter()
    res = subprocess.run(
        [str(kolv_bin), "bind", "python", str(src), "--name", "etl_kernel", "--release", "--out", str(out_dir)],
        cwd=KOLV_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    _ = res
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return compile_ms, importlib.import_module("etl_kernel")


def build_rust_ext(out_dir: pathlib.Path) -> tuple[float, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rs = CASE_DIR / "rust_baseline.rs"
    shim = CASE_DIR / "rust_shim.c"
    lib_a = out_dir / "librust_arrow.a"
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    inc = sysconfig.get_path("include")
    so_path = out_dir / f"rust_arrow_ext{suffix}"

    t0 = time.perf_counter()
    subprocess.run(
        ["rustc", "-O", "--edition", "2024", "--crate-type", "staticlib", str(rs), "-o", str(lib_a)],
        check=True,
        capture_output=True,
        text=True,
    )
    cmd = ["clang", "-O3", "-Wall", "-Werror", "-I", inc]
    if sys.platform == "darwin":
        cmd += ["-bundle", "-undefined", "dynamic_lookup"]
    else:
        cmd += ["-shared", "-fPIC"]
    cmd += [str(shim), str(lib_a), "-o", str(so_path)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return compile_ms, importlib.import_module("rust_arrow_ext")


def make_batches():
    rng = np.random.default_rng(14)
    batches = []
    for _ in range(BATCHES):
        price = rng.uniform(10.0, 120.0, size=ROWS_PER_BATCH).astype(np.float64)
        qty = rng.uniform(1.0, 10.0, size=ROWS_PER_BATCH).astype(np.float64)
        disc = rng.uniform(0.0, 0.25, size=ROWS_PER_BATCH).astype(np.float64)
        batches.append((price, qty, disc))
    return batches


def bench_fn(fn, iters: int = 15, warmup: int = 3) -> tuple[float, float]:
    val = 0.0
    for _ in range(warmup):
        val = fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        val = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times)), float(val)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kolv-bin", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    work = pathlib.Path(tempfile.mkdtemp(prefix="kolv_cs1_"))
    try:
        kolv_compile_ms, kolv_ext = build_kolv_ext(pathlib.Path(args.kolv_bin), work / "kolv")
        rust_compile_ms, rust_ext = build_rust_ext(work / "rust")
        batches = make_batches()

        # Verify zero-copy pointer identity on batch 0.
        p0, _, _ = batches[0]
        assert kolv_ext._kolv_arrow_data_ptr(_ArrowCapsuleWrap(kolv_ext, p0)) == p0.__array_interface__["data"][0]

        def run_numpy() -> float:
            acc = 0.0
            for p, q, d in batches:
                m = p >= MIN_PRICE
                acc += float(np.sum(p[m] * q[m] * (1.0 - d[m])))
            return acc

        def run_kolv() -> float:
            acc = 0.0
            for p, q, d in batches:
                acc += kolv_ext.arrow_etl_batch(
                    _ArrowCapsuleWrap(kolv_ext, p),
                    _ArrowCapsuleWrap(kolv_ext, q),
                    _ArrowCapsuleWrap(kolv_ext, d),
                    ROWS_PER_BATCH,
                    MIN_PRICE,
                )
            return acc

        def run_kolv_mt() -> float:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        kolv_ext.arrow_etl_batch,
                        _ArrowCapsuleWrap(kolv_ext, p),
                        _ArrowCapsuleWrap(kolv_ext, q),
                        _ArrowCapsuleWrap(kolv_ext, d),
                        ROWS_PER_BATCH,
                        MIN_PRICE,
                    )
                    for p, q, d in batches
                ]
                return sum(f.result() for f in futs)

        def run_rust() -> float:
            acc = 0.0
            for p, q, d in batches:
                acc += rust_ext.rust_arrow_etl_batch(
                    _ArrowCapsuleWrap(kolv_ext, p),
                    _ArrowCapsuleWrap(kolv_ext, q),
                    _ArrowCapsuleWrap(kolv_ext, d),
                    ROWS_PER_BATCH,
                    MIN_PRICE,
                )
            return acc

        def run_rust_mt() -> float:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        rust_ext.rust_arrow_etl_batch,
                        _ArrowCapsuleWrap(kolv_ext, p),
                        _ArrowCapsuleWrap(kolv_ext, q),
                        _ArrowCapsuleWrap(kolv_ext, d),
                        ROWS_PER_BATCH,
                        MIN_PRICE,
                    )
                    for p, q, d in batches
                ]
                return sum(f.result() for f in futs)

        # Pure Python scalar loop over first batch scaled / full 4 batches for tractable verification
        py_batches = [(p.tolist(), q.tolist(), d.tolist()) for p, q, d in batches]

        def run_pure_python() -> float:
            acc = 0.0
            for ps, qs, ds in py_batches:
                for i in range(ROWS_PER_BATCH):
                    p = ps[i]
                    if p >= MIN_PRICE:
                        acc += p * qs[i] * (1.0 - ds[i])
            return acc

        ref_np = run_numpy()
        assert abs(run_kolv() - ref_np) / ref_np < 1e-10
        assert abs(run_kolv_mt() - ref_np) / ref_np < 1e-10
        assert abs(run_rust() - ref_np) / ref_np < 1e-10
        assert abs(run_rust_mt() - ref_np) / ref_np < 1e-10
        assert abs(run_pure_python() - ref_np) / ref_np < 1e-10
        assert kolv_ext._kolv_live_allocs() == 0

        if args.verify_only:
            print(json.dumps({"case_study": "01_arrow_etl", "verified": True, "checksum": ref_np}))
            return

        py_ms, _ = bench_fn(run_pure_python, iters=5, warmup=1)
        np_ms, _ = bench_fn(run_numpy)
        rust_ms, _ = bench_fn(run_rust)
        rust_mt_ms, _ = bench_fn(run_rust_mt)
        kolv_ms, _ = bench_fn(run_kolv)
        kolv_mt_ms, _ = bench_fn(run_kolv_mt)

        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024 * 1024 if sys.platform == "darwin" else 1024
        )
        print(
            json.dumps(
                {
                    "case_study": "01_arrow_etl",
                    "rows": BATCHES * ROWS_PER_BATCH,
                    "pure_python_ms": round(py_ms, 3),
                    "numpy_ms": round(np_ms, 3),
                    "rust_1t_ms": round(rust_ms, 3),
                    "rust_4t_ms": round(rust_mt_ms, 3),
                    "kolv_1t_ms": round(kolv_ms, 3),
                    "kolv_4t_ms": round(kolv_mt_ms, 3),
                    "kolv_compile_ms": round(kolv_compile_ms, 1),
                    "rust_compile_ms": round(rust_compile_ms, 1),
                    "kolv_glue_loc": 0,
                    "rust_glue_loc": len((CASE_DIR / "rust_shim.c").read_text().splitlines()),
                    "rss_mb": round(rss_mb, 1),
                    "checksum": round(ref_np, 4),
                }
            )
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
