from __future__ import annotations

import ctypes
import gc
import numpy as np
import pytest


class _ArrowArrayWrapper:
    def __init__(self, sample_ext, arr: np.ndarray) -> None:
        self._sample_ext = sample_ext
        self._arr = arr

    def __arrow_c_array__(self, requested_schema=None):
        return (None, self._sample_ext._kolv_export_arrow_f64(self._arr))


class _ArrowDeviceWrapper:
    def __init__(self, sample_ext, arr: np.ndarray, device_type: int, device_id: int = 0) -> None:
        self._sample_ext = sample_ext
        self._arr = arr
        self._device_type = device_type
        self._device_id = device_id

    def __arrow_c_device_array__(self, requested_schema=None):
        cap = self._sample_ext._kolv_export_arrow_device_f64(
            self._arr, self._device_type, self._device_id
        )
        return (None, cap)


class _ArrowSchema(ctypes.Structure):
    pass


class _ArrowArray(ctypes.Structure):
    pass


_RELEASE_SCHEMA_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))
_RELEASE_ARRAY_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))

_ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.c_void_p),
    ("dictionary", ctypes.c_void_p),
    ("release", _RELEASE_SCHEMA_FN),
    ("private_data", ctypes.c_void_p),
]

_ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.c_void_p),
    ("dictionary", ctypes.c_void_p),
    ("release", _RELEASE_ARRAY_FN),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArrayStream(ctypes.Structure):
    pass


_GET_SCHEMA_FN = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_ArrowArrayStream), ctypes.POINTER(_ArrowSchema)
)
_GET_NEXT_FN = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_ArrowArrayStream), ctypes.POINTER(_ArrowArray)
)
_GET_ERR_FN = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(_ArrowArrayStream))
_RELEASE_STREAM_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArrayStream))

_ArrowArrayStream._fields_ = [
    ("get_schema", _GET_SCHEMA_FN),
    ("get_next", _GET_NEXT_FN),
    ("get_last_error", _GET_ERR_FN),
    ("release", _RELEASE_STREAM_FN),
    ("private_data", ctypes.c_void_p),
]

ctypes.pythonapi.PyCapsule_New.restype = ctypes.py_object
ctypes.pythonapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


class _CtypesArrowStreamProducer:
    def __init__(self, batches: list[np.ndarray]) -> None:
        self.batches = batches
        self.idx = 0
        self.pinned: list[tuple[np.ndarray, object]] = []
        self.released = False

        @_RELEASE_ARRAY_FN
        def _rel_arr(arr_ptr):
            arr_ptr.contents.release = _RELEASE_ARRAY_FN()

        self._rel_arr_cb = _rel_arr

        @_GET_SCHEMA_FN
        def _get_schema(_stream, _out):
            return 0

        @_GET_NEXT_FN
        def _get_next(_stream, out_arr):
            if self.idx >= len(self.batches):
                out_arr.contents.release = _RELEASE_ARRAY_FN()
                return 0
            arr = self.batches[self.idx]
            self.idx += 1
            bufs = (ctypes.c_void_p * 2)(0, arr.__array_interface__["data"][0])
            self.pinned.append((arr, bufs))
            out_arr.contents.length = len(arr)
            out_arr.contents.null_count = 0
            out_arr.contents.offset = 0
            out_arr.contents.n_buffers = 2
            out_arr.contents.n_children = 0
            out_arr.contents.buffers = bufs
            out_arr.contents.children = None
            out_arr.contents.dictionary = None
            out_arr.contents.release = self._rel_arr_cb
            out_arr.contents.private_data = None
            return 0

        @_GET_ERR_FN
        def _get_err(_stream):
            return None

        @_RELEASE_STREAM_FN
        def _rel_stream(stream_ptr):
            self.released = True
            self.pinned.clear()
            stream_ptr.contents.release = _RELEASE_STREAM_FN()

        self._cbs = (_get_schema, _get_next, _get_err, _rel_stream)
        self.c_stream = _ArrowArrayStream(
            _get_schema, _get_next, _get_err, _rel_stream, None
        )

    def __arrow_c_stream__(self, requested_schema=None):
        return ctypes.pythonapi.PyCapsule_New(
            ctypes.addressof(self.c_stream), b"arrow_array_stream", None
        )


def test_arrow_array_zero_copy_address_and_sum(sample_ext) -> None:
    arr = np.arange(256, dtype=np.float64) * 0.5
    wrapper = _ArrowArrayWrapper(sample_ext, arr)
    ptr_expected = arr.__array_interface__["data"][0]
    assert sample_ext._kolv_arrow_data_ptr(wrapper) == ptr_expected

    sample_ext._kolv_reset_alloc_count()
    out = sample_ext.sum_arrow(wrapper, len(arr))
    assert out == pytest.approx(float(np.sum(arr)))
    assert sample_ext._kolv_last_kernel_allocs() == 0
    assert sample_ext._kolv_live_allocs() == 0


def test_arrow_device_cpu_and_non_cpu_handling(sample_ext) -> None:
    arr = np.ones(128, dtype=np.float64) * 3.0
    cpu_wrap = _ArrowDeviceWrapper(sample_ext, arr, device_type=1, device_id=0)
    dev_type, dev_id, ptr, length = sample_ext._kolv_arrow_device_info(cpu_wrap)
    assert (dev_type, dev_id, ptr, length) == (1, 0, arr.__array_interface__["data"][0], 128)
    assert sample_ext.sum_arrow_device(cpu_wrap, 128) == pytest.approx(384.0)

    cuda_wrap = _ArrowDeviceWrapper(sample_ext, arr, device_type=2, device_id=1)
    assert sample_ext._kolv_arrow_device_info(cuda_wrap)[:2] == (2, 1)
    with pytest.raises(ValueError, match="non-CPU ArrowDeviceArray"):
        sample_ext.sum_arrow_device(cuda_wrap, 128)
    assert sample_ext._kolv_live_allocs() == 0


def test_arrow_stream_multi_batch_zero_copy(sample_ext) -> None:
    batches = [
        np.arange(100, dtype=np.float64),
        np.ones(50, dtype=np.float64) * 4.5,
        np.linspace(1.0, 2.0, 25, dtype=np.float64),
    ]
    producer = _CtypesArrowStreamProducer(batches)
    sample_ext._kolv_reset_alloc_count()
    total = sample_ext.sum_arrow_stream(producer)
    expected = sum(float(np.sum(b)) for b in batches)
    assert total == pytest.approx(expected)
    assert producer.released is True
    assert sample_ext._kolv_last_kernel_allocs() == 0
    assert sample_ext._kolv_live_allocs() == 0


def test_10k_arrow_capsules_deleter_and_zero_leaks(sample_ext) -> None:
    arr = np.arange(32, dtype=np.float64)
    expected = float(np.sum(arr))
    sample_ext._kolv_reset_alloc_count()
    before_del = sample_ext._kolv_deleter_call_count()

    for _ in range(10_000):
        cap = sample_ext._kolv_export_arrow_f64(arr)
        assert sample_ext.sum_arrow(cap, 32) == pytest.approx(expected)
    del cap
    gc.collect()

    assert sample_ext._kolv_deleter_call_count() - before_del == 10_000
    assert sample_ext._kolv_live_allocs() == 0
