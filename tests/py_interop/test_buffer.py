from __future__ import annotations

import array
import gc
import numpy as np
import pytest


def test_py_buffer_zero_copy_pointer_and_mutation(sample_ext) -> None:
    arr = np.arange(16, dtype=np.float64)
    ptr_before = arr.__array_interface__["data"][0]
    assert sample_ext._kolv_buffer_ptr(arr) == ptr_before

    sample_ext._kolv_reset_alloc_count()
    total = sample_ext.sum_slice(arr, len(arr))
    assert total == pytest.approx(float(np.sum(arr)))
    assert sample_ext._kolv_last_kernel_allocs() == 0

    sample_ext.scale_add_inplace(arr, len(arr), 2.5, -1.0)
    assert arr.__array_interface__["data"][0] == ptr_before
    expected = np.arange(16, dtype=np.float64) * 2.5 - 1.0
    np.testing.assert_allclose(arr, expected)
    assert sample_ext._kolv_live_allocs() == 0


def test_py_buffer_rejects_readonly_for_inout(sample_ext) -> None:
    ro_arr = np.arange(8, dtype=np.float64)
    ro_arr.flags.writeable = False
    assert sample_ext.sum_slice(ro_arr, len(ro_arr)) == pytest.approx(28.0)
    with pytest.raises((TypeError, BufferError, ValueError)):
        sample_ext.scale_add_inplace(ro_arr, len(ro_arr), 2.0, 0.0)

    raw_bytes = array.array("d", [1.0, 2.0, 3.0]).tobytes()
    assert sample_ext.sum_slice(raw_bytes, 3) == pytest.approx(6.0)
    with pytest.raises((TypeError, BufferError, ValueError)):
        sample_ext.scale_add_inplace(raw_bytes, 3, 2.0, 0.0)


def test_scalar_result_option_str_and_vec_conversions(sample_ext) -> None:
    sample_ext._kolv_reset_alloc_count()
    assert sample_ext.safe_div(9.0, 3.0) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="division by zero"):
        sample_ext.safe_div(9.0, 0.0)

    assert sample_ext.find_positive(42) == 42
    assert sample_ext.find_positive(-5) is None

    before_del = sample_ext._kolv_deleter_call_count()
    assert sample_ext.str_byte_len("kolv-python") == 11
    assert sample_ext._kolv_deleter_call_count() > before_del

    assert sample_ext.sum_vec_ints([10, 20, 30, 40], 4) == 100
    assert sample_ext._kolv_live_allocs() == 0


def test_10k_buffer_calls_zero_leaks(sample_ext) -> None:
    arr = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    expected = float(np.sum(arr))
    sample_ext._kolv_reset_alloc_count()
    for _ in range(10_000):
        out = sample_ext.sum_slice(arr, 64)
        assert out == pytest.approx(expected)
        assert sample_ext._kolv_last_kernel_allocs() == 0
    gc.collect()
    assert sample_ext._kolv_live_allocs() == 0
