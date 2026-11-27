from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import sys
import time
import numpy as np
import pytest


def test_free_threaded_module_slot_and_stubs(sample_ext, built_wheel_dir) -> None:
    if sys.version_info >= (3, 13):
        assert sample_ext.__kolv_gil_not_used__ is True
    assert sample_ext.__kolv_runtime_mode__ == "zero_runtime"

    pyi_text = (built_wheel_dir / "sample_ext.pyi").read_text(encoding="utf-8")
    assert "class ArrowArrayExportable(Protocol):" in pyi_text
    assert "class DlPackExportable(Protocol):" in pyi_text
    assert "def sum_arrow(arr: ArrowArrayExportable, n: int) -> float: ..." in pyi_text
    assert "def sum_dlpack(t: DlPackExportable, n: int) -> float: ..." in pyi_text
    assert "def safe_div(a: float, b: float) -> float: ..." in pyi_text


def test_multithreaded_interop_and_deleter_safety(sample_ext) -> None:
    sample_ext._kolv_reset_alloc_count()
    before_del = sample_ext._kolv_deleter_call_count()

    def worker(tid: int) -> float:
        local = np.full(64, float(tid + 1), dtype=np.float64)
        acc = 0.0
        for i in range(250):
            acc += sample_ext.sum_slice(local, 64)
            cap = sample_ext._kolv_export_arrow_f64(local)
            acc += sample_ext.sum_arrow(cap, 64)
            dl_cap = sample_ext._kolv_export_dlpack_f64(local, 1, 0)
            acc += sample_ext.sum_dlpack(dl_cap, 64)
            assert sample_ext.str_byte_len(f"worker-{tid}-{i}") >= 10
            if i % 50 == 0:
                with pytest.raises(ValueError, match="division by zero"):
                    sample_ext.safe_div(1.0, 0.0)
        return acc

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))

    gc.collect()
    for tid, total in enumerate(results):
        expected = 250 * 3 * 64 * float(tid + 1)
        assert total == pytest.approx(expected)

    # 8 threads * 250 iters * (Arrow deleter + DLPack deleter + Str deleter)
    assert sample_ext._kolv_deleter_call_count() - before_del >= 8 * 250 * 3
    assert sample_ext._kolv_live_allocs() == 0


def test_gil_released_parallel_compute_throughput(sample_ext) -> None:
    arr = np.ones(4096, dtype=np.float64) * 1.5
    reps = 1200

    # Warmup
    assert sample_ext.cpu_spin_work(arr, 4096, 10) > 0.0

    t0 = time.perf_counter()
    for _ in range(4):
        sample_ext.cpu_spin_work(arr, 4096, reps)
    seq_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(sample_ext.cpu_spin_work, arr, 4096, reps) for _ in range(4)]
        for f in futs:
            assert f.result() > 0.0
    par_s = time.perf_counter() - t1

    # Py_BEGIN_ALLOW_THREADS lets 4 OS threads execute Kolv compute simultaneously.
    assert par_s < seq_s * 0.75, f"expected parallel speedup, got seq={seq_s:.4f}s par={par_s:.4f}s"
