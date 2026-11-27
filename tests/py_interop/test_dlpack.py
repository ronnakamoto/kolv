from __future__ import annotations

import gc
import numpy as np
import pytest


def test_numpy_dlpack_zero_copy_and_sum(sample_ext) -> None:
    arr = np.arange(256, dtype=np.float64) * 1.25
    assert hasattr(arr, "__dlpack__")
    assert arr.__dlpack_device__() == (1, 0)

    expected_ptr = arr.__array_interface__["data"][0]
    dev_type, dev_id, ptr, ndim, elems = sample_ext._kolv_dlpack_info(arr)
    assert (dev_type, dev_id, ptr, ndim, elems) == (1, 0, expected_ptr, 1, 256)

    sample_ext._kolv_reset_alloc_count()
    assert sample_ext.sum_dlpack(arr, len(arr)) == pytest.approx(float(np.sum(arr)))
    assert sample_ext._kolv_last_kernel_allocs() == 0
    assert sample_ext._kolv_live_allocs() == 0


def test_dlpack_single_consumption_and_error_checks(sample_ext) -> None:
    arr = np.ones(32, dtype=np.float64)
    cap = arr.__dlpack__()
    assert sample_ext.sum_dlpack(cap, 32) == pytest.approx(32.0)

    with pytest.raises(ValueError):
        sample_ext.sum_dlpack(cap, 32)

    wrong_dtype = np.arange(16, dtype=np.float32)
    with pytest.raises(TypeError, match="dtype mismatch"):
        sample_ext.sum_dlpack(wrong_dtype, 16)

    metal_cap = sample_ext._kolv_export_dlpack_f64(arr, 8, 0)
    with pytest.raises(ValueError, match="non-CPU DLPack tensor"):
        sample_ext.sum_dlpack(metal_cap, 32)
    assert sample_ext._kolv_live_allocs() == 0


def test_10k_dlpack_transfers_zero_leaks(sample_ext) -> None:
    arr = np.linspace(-2.0, 5.0, 48, dtype=np.float64)
    expected = float(np.sum(arr))
    sample_ext._kolv_reset_alloc_count()
    before_del = sample_ext._kolv_deleter_call_count()

    for _ in range(10_000):
        assert sample_ext.sum_dlpack(arr, 48) == pytest.approx(expected)
        cap = sample_ext._kolv_export_dlpack_f64(arr, 1, 0)
        assert sample_ext.sum_dlpack(cap, 48) == pytest.approx(expected)
    del cap
    gc.collect()

    assert sample_ext._kolv_deleter_call_count() - before_del == 10_000
    assert sample_ext._kolv_live_allocs() == 0
