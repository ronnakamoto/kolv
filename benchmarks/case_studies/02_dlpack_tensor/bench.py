#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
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
N = 1_048_576
MEAN = 0.5
INV_STD = 3.2


def build_kolv_ext(kolv_bin: pathlib.Path, out_dir: pathlib.Path) -> tuple[float, object]:
    src = CASE_DIR / "tensor_kernel.kolv"
    t0 = time.perf_counter()
    subprocess.run(
        [str(kolv_bin), "bind", "python", str(src), "--name", "tensor_kernel", "--release", "--out", str(out_dir)],
        cwd=KOLV_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return compile_ms, importlib.import_module("tensor_kernel")


def build_rust_ext(out_dir: pathlib.Path) -> tuple[float, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rs = CASE_DIR / "rust_baseline.rs"
    shim = CASE_DIR / "rust_shim.c"
    lib_a = out_dir / "librust_dlpack.a"
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    inc = sysconfig.get_path("include")
    so_path = out_dir / f"rust_dlpack_ext{suffix}"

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
    return compile_ms, importlib.import_module("rust_dlpack_ext")


def bench_ms(fn, iters: int = 15, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kolv-bin", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    work = pathlib.Path(tempfile.mkdtemp(prefix="kolv_cs2_"))
    try:
        kolv_compile_ms, kolv_ext = build_kolv_ext(pathlib.Path(args.kolv_bin), work / "kolv")
        rust_compile_ms, rust_ext = build_rust_ext(work / "rust")

        rng = np.random.default_rng(7)
        src = rng.uniform(0.0, 1.0, size=N).astype(np.float64)
        dst_np = np.zeros_like(src)
        dst_kolv = np.zeros_like(src)
        dst_rust = np.zeros_like(src)
        dst_mt = np.zeros_like(src)

        # Verify zero-copy pointer identity on DLPack and device validation.
        assert kolv_ext._kolv_dlpack_info(src)[2] == src.__array_interface__["data"][0]
        gpu_cap = kolv_ext._kolv_export_dlpack_f64(src, 8, 0)
        try:
            kolv_ext.dlpack_norm_stats(gpu_cap, N)
            raise AssertionError("expected Metal device check error")
        except ValueError:
            pass

        def run_numpy() -> None:
            z = (src - MEAN) * INV_STD
            dst_np[2:-2] = 0.1 * z[:-4] + 0.2 * z[1:-3] + 0.4 * z[2:-2] + 0.2 * z[3:-1] + 0.1 * z[4:]
            _ = float(np.dot(dst_np, dst_np))

        def run_kolv() -> float:
            kolv_ext.normalize_and_smooth(src, dst_kolv, N, MEAN, INV_STD)
            return kolv_ext.dlpack_norm_stats(dst_kolv, N)

        chunks = 8
        chunk_len = N // chunks

        def run_kolv_mt() -> float:
            # Disjoint windows across chunks with overlap halo for 5-tap stencil
            def task(idx: int) -> float:
                lo = max(0, idx * chunk_len - 2)
                hi = min(N, (idx + 1) * chunk_len + 2)
                sub_s = src[lo:hi]
                sub_d = dst_mt[lo:hi]
                kolv_ext.normalize_and_smooth(sub_s, sub_d, hi - lo, MEAN, INV_STD)
                return kolv_ext.dlpack_norm_stats(dst_mt[idx * chunk_len : (idx + 1) * chunk_len], chunk_len)

            with ThreadPoolExecutor(max_workers=4) as pool:
                return sum(pool.map(task, range(chunks)))

        def run_rust() -> float:
            rust_ext.rust_normalize_and_smooth(src, dst_rust, N, MEAN, INV_STD)
            return rust_ext.rust_dlpack_norm_stats(dst_rust, N)

        def run_rust_mt() -> float:
            def task(idx: int) -> float:
                lo = max(0, idx * chunk_len - 2)
                hi = min(N, (idx + 1) * chunk_len + 2)
                rust_ext.rust_normalize_and_smooth(src[lo:hi], dst_rust[lo:hi], hi - lo, MEAN, INV_STD)
                return rust_ext.rust_dlpack_norm_stats(dst_rust[idx * chunk_len : (idx + 1) * chunk_len], chunk_len)

            with ThreadPoolExecutor(max_workers=4) as pool:
                return sum(pool.map(task, range(chunks)))

        src_py = src.tolist()
        dst_py = [0.0] * N

        def run_pure_python() -> float:
            acc = 0.0
            for i in range(2, N - 2):
                a = (src_py[i - 2] - MEAN) * INV_STD
                b = (src_py[i - 1] - MEAN) * INV_STD
                c = (src_py[i] - MEAN) * INV_STD
                d = (src_py[i + 1] - MEAN) * INV_STD
                e = (src_py[i + 2] - MEAN) * INV_STD
                v = 0.1 * a + 0.2 * b + 0.4 * c + 0.2 * d + 0.1 * e
                dst_py[i] = v
                acc += v * v
            return acc

        run_numpy()
        ref = float(np.dot(dst_np, dst_np))
        kolv_sum = run_kolv()
        rust_sum = run_rust()
        assert np.allclose(dst_kolv, dst_np, atol=1e-12)
        assert abs(kolv_sum - ref) / ref < 1e-10
        assert abs(rust_sum - ref) / ref < 1e-10
        assert abs(run_kolv_mt() - ref) / ref < 1e-10
        if args.verify_only:
            py_tiny = 0.0
            for i in range(2, 100):
                a = (src_py[i - 2] - MEAN) * INV_STD
                b = (src_py[i - 1] - MEAN) * INV_STD
                c = (src_py[i] - MEAN) * INV_STD
                d = (src_py[i + 1] - MEAN) * INV_STD
                e = (src_py[i + 2] - MEAN) * INV_STD
                v = 0.1 * a + 0.2 * b + 0.4 * c + 0.2 * d + 0.1 * e
                py_tiny += v * v
            assert abs(py_tiny - float(np.dot(dst_np[2:100], dst_np[2:100]))) < 1e-9
            print(json.dumps({"case_study": "02_dlpack_tensor", "verified": True, "checksum": ref}))
            return

        py_ms = bench_ms(run_pure_python, iters=3, warmup=1)
        np_ms = bench_ms(run_numpy)
        rust_ms = bench_ms(run_rust)
        rust_mt_ms = bench_ms(run_rust_mt)
        kolv_ms = bench_ms(run_kolv)
        kolv_mt_ms = bench_ms(run_kolv_mt)

        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024 * 1024 if sys.platform == "darwin" else 1024
        )
        print(
            json.dumps(
                {
                    "case_study": "02_dlpack_tensor",
                    "elements": N,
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
                    "checksum": round(ref, 4),
                }
            )
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
