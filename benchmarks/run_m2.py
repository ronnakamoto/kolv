#!/usr/bin/env python3
"""Reproducible M2 Performance Gate & Rules-Aligned Benchmark Runner for Kolv."""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass


SHOOTOUT_BENCHES = [
    "nbody",
    "fannkuch_redux",
    "binary_trees",
    "spectral_norm",
    "k_nucleotide",
    "mandelbrot",
]

ADVERSARIAL_BENCHES = [
    "rc_contention",
    "deep_graph_arena",
    "ast_rewrite_fip",
]


@dataclass
class LangMetrics:
    median_ms: float
    iqr_ms: float
    p99_ms: float
    rss_mib: float
    stripped_kb: float
    stdout_match: bool


@dataclass
class BenchResult:
    suite: str
    name: str
    kolv: LangMetrics
    c: LangMetrics
    rust: LangMetrics
    kolv_over_c: float
    kolv_over_rust: float
    inner_allocs: int | None
    parity_ok: bool


@dataclass
class CompileScaleResult:
    loc: int
    files: int
    cold_cranelift_dev_s: float
    inc_leaf_dev_s: float
    inc_cache_hits: int
    inc_cache_misses: int
    cold_llvm_thinlto_rel_s: float


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = p * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def run_checked(cmd: list[str], cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


def stripped_size_kb(binary_path: pathlib.Path, scratch_dir: pathlib.Path) -> float:
    stripped = scratch_dir / f"{binary_path.name}.stripped"
    shutil.copy2(binary_path, stripped)
    strip_cmd = ["strip", "-x", str(stripped)] if platform.system() == "Darwin" else ["strip", str(stripped)]
    subprocess.run(strip_cmd, capture_output=True)
    return stripped.stat().st_size / 1024.0


def measure_peak_rss_mib(exe: pathlib.Path) -> float:
    time_bin = pathlib.Path("/usr/bin/time")
    if not time_bin.exists():
        return 0.0
    flag = "-l" if platform.system() == "Darwin" else "-v"
    proc = subprocess.run([str(time_bin), flag, str(exe)], capture_output=True, text=True)
    text = proc.stderr + "\n" + proc.stdout
    if platform.system() == "Darwin":
        m = re.search(r"(\d+)\s+maximum resident set size", text)
        if m:
            return int(m.group(1)) / (1024.0 * 1024.0)
    else:
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        if m:
            return int(m.group(1)) / 1024.0
    return 0.0


def time_binary(
    exe: pathlib.Path,
    warmups: int,
    iterations: int,
    expected: str,
    check_allocs: bool,
) -> tuple[LangMetrics, int | None, str]:
    env = os.environ.copy()
    if check_allocs:
        env["KOLV_REPORT_ALLOCS"] = "1"

    first_proc = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
    if first_proc.returncode != 0:
        raise RuntimeError(
            f"execution failed ({first_proc.returncode}): {exe}\n{first_proc.stderr}"
        )
    captured_out = first_proc.stdout
    allocs: int | None = None
    if check_allocs:
        m = re.search(r"KOLV_INNER_ALLOCS=(\d+)", first_proc.stderr)
        if m:
            allocs = int(m.group(1))

    for _ in range(max(0, warmups - 1)):
        subprocess.run([str(exe)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    samples_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        proc = subprocess.run([str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"iteration failed ({proc.returncode}) for {exe}")
        samples_ms.append(dt_ms)

    samples_ms.sort()
    q1 = percentile(samples_ms, 0.25)
    q3 = percentile(samples_ms, 0.75)
    rss_mib = measure_peak_rss_mib(exe)
    size_kb = stripped_size_kb(exe, exe.parent)

    return (
        LangMetrics(
            median_ms=statistics.median(samples_ms),
            iqr_ms=q3 - q1,
            p99_ms=percentile(samples_ms, 0.99),
            rss_mib=rss_mib,
            stripped_kb=size_kb,
            stdout_match=(captured_out == expected),
        ),
        allocs,
        captured_out,
    )


def compile_and_benchmark_one(
    root: pathlib.Path,
    suite: str,
    name: str,
    work_dir: pathlib.Path,
    warmups: int,
    iterations: int,
    verify_outputs: bool,
) -> BenchResult:
    bdir = root / "benchmarks" / suite / name
    kolv_bin = root / "target/release/kolv"
    rt_lib = root / "target/release" / (
        "libkolv_rt_sched.a" if name == "rc_contention" else "libkolv_rt_core.a"
    )

    bc_path = work_dir / f"{name}.bc"
    kolv_exe = work_dir / f"{name}_kolv"
    c_exe = work_dir / f"{name}_c"
    rust_exe = work_dir / f"{name}_rs"

    run_checked([str(kolv_bin), "check", str(bdir / "bench.kolv")], cwd=work_dir)
    run_checked(
        [
            str(kolv_bin),
            "build",
            "--release",
            "--emit=bc",
            "--cache-dir",
            str(work_dir / "kolv_cache"),
            "-o",
            str(bc_path),
            str(bdir / "bench.kolv"),
        ],
        cwd=work_dir,
    )
    run_checked(
        [
            "clang",
            "-x",
            "none",
            "-O3",
            "-flto=thin",
            str(bc_path),
            str(bdir / "driver.c"),
            str(rt_lib),
            "-lm",
            "-lpthread",
            "-o",
            str(kolv_exe),
        ]
    )
    run_checked(["clang", "-O3", str(bdir / "bench.c"), "-lm", "-lpthread", "-o", str(c_exe)])
    run_checked(["rustc", "-C", "opt-level=3", str(bdir / "bench.rs"), "-o", str(rust_exe)])

    expected_path = bdir / "expected.txt"
    if not expected_path.exists():
        raise RuntimeError(f"missing {expected_path}")
    expected = expected_path.read_text()

    check_allocs = name in ("deep_graph_arena", "ast_rewrite_fip")
    k_met, inner_allocs, k_out = time_binary(kolv_exe, warmups, iterations, expected, check_allocs)
    c_met, _, c_out = time_binary(c_exe, warmups, iterations, expected, False)
    r_met, _, r_out = time_binary(rust_exe, warmups, iterations, expected, False)

    parity_ok = (k_out == c_out == r_out == expected)
    if verify_outputs and not parity_ok:
        raise RuntimeError(
            f"stdout mismatch on {suite}/{name}:\n"
            f"expected={expected!r}\nkolv={k_out!r}\nc={c_out!r}\nrust={r_out!r}"
        )

    return BenchResult(
        suite=suite,
        name=name,
        kolv=k_met,
        c=c_met,
        rust=r_met,
        kolv_over_c=k_met.median_ms / max(c_met.median_ms, 1e-6),
        kolv_over_rust=k_met.median_ms / max(r_met.median_ms, 1e-6),
        inner_allocs=inner_allocs,
        parity_ok=parity_ok,
    )


def run_compile_scale(root: pathlib.Path, work_dir: pathlib.Path) -> CompileScaleResult:
    kolv_bin = str(root / "target/release/kolv")
    ws = work_dir / "compile_scale_ws"
    scale_dir = work_dir / "compile_scale_run"
    scale_dir.mkdir(parents=True, exist_ok=True)
    run_checked(["python3", str(root / "benchmarks/compile_scale/generate.py"), "--out", str(ws), "--loc", "100000"])
    files = sorted(ws.glob("*.kolv"))
    loc = sum(p.read_text().count("\n") for p in files)
    mods = sorted(ws.glob("mod_*.kolv"))

    t0 = time.perf_counter()
    run_checked([kolv_bin, "build", "--emit=obj", str(ws)], cwd=scale_dir)
    cold_dev_s = time.perf_counter() - t0

    mods[-1].write_text(mods[-1].read_text() + "\nfn _m2_inc_leaf() -> Int:\n    return 99\n")
    t0 = time.perf_counter()
    inc_proc = run_checked([kolv_bin, "build", "--emit=obj", "--explain-cache", str(ws)], cwd=scale_dir)
    inc_dev_s = time.perf_counter() - t0
    hits = sum(1 for ln in inc_proc.stdout.splitlines() if "hit=true" in ln)
    misses = sum(1 for ln in inc_proc.stdout.splitlines() if "hit=false" in ln)

    run_checked([kolv_bin, "clean"], cwd=scale_dir)
    shutil.rmtree(scale_dir / ".kolv", ignore_errors=True)
    t0 = time.perf_counter()
    run_checked([kolv_bin, "build", "--release", "--emit=bc", str(ws)], cwd=scale_dir)
    cold_rel_s = time.perf_counter() - t0

    return CompileScaleResult(
        loc=loc,
        files=len(files),
        cold_cranelift_dev_s=cold_dev_s,
        inc_leaf_dev_s=inc_dev_s,
        inc_cache_hits=hits,
        inc_cache_misses=misses,
        cold_llvm_thinlto_rel_s=cold_rel_s,
    )


def print_markdown_report(
    results: list[BenchResult],
    scale: CompileScaleResult | None,
) -> tuple[float, float, list[str]]:
    shootout = [r for r in results if r.suite == "shootout"]
    adversarial = [r for r in results if r.suite == "adversarial"]

    print("\n## M2 Shootout Benchmarks\n")
    print("| Benchmark | Kolv med (IQR / p99 ms) | C -O3 med (ms) | Rust -O3 med (ms) | Kolv/C | Kolv/Rust | Kolv RSS (MiB) | Kolv Size (KB) | Parity |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in shootout:
        print(
            f"| `{r.name}` | {r.kolv.median_ms:.1f} ({r.kolv.iqr_ms:.1f} / {r.kolv.p99_ms:.1f}) | "
            f"{r.c.median_ms:.1f} | {r.rust.median_ms:.1f} | {r.kolv_over_c:.2f}x | {r.kolv_over_rust:.2f}x | "
            f"{r.kolv.rss_mib:.1f} | {r.kolv.stripped_kb:.1f} | {'PASS' if r.parity_ok else 'FAIL'} |"
        )

    geomean_c = (
        math.exp(sum(math.log(r.kolv_over_c) for r in shootout) / len(shootout))
        if shootout
        else 0.0
    )
    max_c = max((r.kolv_over_c for r in shootout), default=0.0)
    if shootout:
        print(f"\nShootout Geometric Mean (Kolv / C): **{geomean_c:.3f}x** (gate <= 1.50x)")
        print(f"Shootout Worst Single Ratio (Kolv / C): **{max_c:.3f}x** (gate <= 2.00x)")

    if adversarial:
        print("\n## M2 Adversarial Benchmarks\n")
        print("| Benchmark | Kolv med (IQR / p99 ms) | C -O3 med (ms) | Rust -O3 med (ms) | Kolv/C | Kolv/Rust | Inner Allocs | Parity |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in adversarial:
            alloc_str = "n/a" if r.inner_allocs is None else str(r.inner_allocs)
            print(
                f"| `{r.name}` | {r.kolv.median_ms:.1f} ({r.kolv.iqr_ms:.1f} / {r.kolv.p99_ms:.1f}) | "
                f"{r.c.median_ms:.1f} | {r.rust.median_ms:.1f} | {r.kolv_over_c:.2f}x | {r.kolv_over_rust:.2f}x | "
                f"{alloc_str} | {'PASS' if r.parity_ok else 'FAIL'} |"
            )

    if scale is not None:
        print("\n## 100k LOC Compile-Scale Gate\n")
        print(f"- Workspace: `{scale.files}` files, `{scale.loc}` LOC")
        print(f"- Cold Cranelift dev (`--emit=obj`): **{scale.cold_cranelift_dev_s:.2f}s** (gate < 30.0s)")
        print(
            f"- Incremental single-leaf dev (`--emit=obj`): **{scale.inc_leaf_dev_s:.3f}s** "
            f"(hits={scale.inc_cache_hits}, misses={scale.inc_cache_misses}, gate < 1.000s)"
        )
        print(f"- Cold LLVM ThinLTO release (`--emit=bc`): **{scale.cold_llvm_thinlto_rel_s:.2f}s** (gate < 60.0s)")

    failures: list[str] = []
    for r in results:
        if not r.parity_ok:
            failures.append(f"output parity failed on {r.suite}/{r.name}")
    if shootout:
        if geomean_c > 1.50:
            failures.append(f"shootout geometric mean {geomean_c:.3f}x > 1.50x")
        if max_c > 2.00:
            failures.append(f"shootout worst ratio {max_c:.3f}x > 2.00x")
    for r in adversarial:
        if r.name in ("deep_graph_arena", "ast_rewrite_fip") and r.inner_allocs != 0:
            failures.append(f"{r.name} inner_allocs={r.inner_allocs} != 0")
        if r.name == "ast_rewrite_fip" and r.kolv.median_ms > r.rust.median_ms:
            failures.append(
                f"ast_rewrite_fip Kolv {r.kolv.median_ms:.1f}ms > Rust Box {r.rust.median_ms:.1f}ms"
            )
    if scale is not None:
        if scale.cold_cranelift_dev_s >= 30.0:
            failures.append(f"cold Cranelift dev {scale.cold_cranelift_dev_s:.2f}s >= 30s")
        if scale.cold_llvm_thinlto_rel_s >= 60.0:
            failures.append(f"cold LLVM ThinLTO release {scale.cold_llvm_thinlto_rel_s:.2f}s >= 60s")
        if scale.inc_leaf_dev_s >= 1.0:
            failures.append(f"incremental single-leaf dev {scale.inc_leaf_dev_s:.3f}s >= 1.0s")

    return geomean_c, max_c, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Kolv M2 benchmark corpus and performance gates.")
    parser.add_argument("--verify-outputs", action="store_true", help="Assert byte-exact parity against C, Rust, and expected.txt")
    parser.add_argument("--iterations", type=int, default=10, help="Measured timed iterations per binary")
    parser.add_argument("--warmups", type=int, default=2, help="Warmup runs per binary")
    parser.add_argument("--gate-check", action="store_true", help="Exit non-zero if any M2 gate criterion fails")
    parser.add_argument("--skip-compile-scale", action="store_true", help="Skip 100k LOC compile-scale benchmark")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset of benchmark names")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON results")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    run_checked(
        ["cargo", "build", "--release", "-p", "kolv-cli", "-p", "kolv-rt-core", "-p", "kolv-rt-sched"],
        cwd=root,
    )

    filter_set = {s.strip() for s in args.only.split(",") if s.strip()}
    plan = [("shootout", n) for n in SHOOTOUT_BENCHES] + [("adversarial", n) for n in ADVERSARIAL_BENCHES]
    if filter_set:
        plan = [(s, n) for s, n in plan if n in filter_set]

    results: list[BenchResult] = []
    scale: CompileScaleResult | None = None
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = pathlib.Path(tmp)
        for suite, name in plan:
            results.append(
                compile_and_benchmark_one(
                    root,
                    suite,
                    name,
                    work_dir,
                    args.warmups,
                    args.iterations,
                    args.verify_outputs,
                )
            )
        if not args.skip_compile_scale:
            scale = run_compile_scale(root, work_dir)

    geomean_c, max_c, failures = print_markdown_report(results, scale)

    if args.json_out:
        payload = {
            "shootout_geomean_c": geomean_c,
            "shootout_max_c": max_c,
            "results": [asdict(r) for r in results],
            "compile_scale": asdict(scale) if scale is not None else None,
            "failures": failures,
        }
        pathlib.Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n")

    if failures:
        print("\nM2 GATE FAILURES:")
        for f in failures:
            print(f"- {f}")
        if args.gate_check:
            return 1
    elif args.gate_check:
        print("\nM2 GATE STATUS: ALL GATES PASSED")

    return 0


if __name__ == "__main__":
    sys.exit(main())
