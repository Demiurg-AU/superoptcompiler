import ctypes
from pathlib import Path
import numpy as np
from frontend.multivar import parse_expression
from frontend.vector_i32 import build_verified_vector_pair


class MemRef1D(ctypes.Structure):
    _fields_ = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("sizes", ctypes.c_int64 * 1),
        ("strides", ctypes.c_int64 * 1),
    ]


def _ref(arr):
    ptr = arr.ctypes.data_as(ctypes.c_void_p)
    return MemRef1D(ptr, ptr, 0, (len(arr),), (1,))


def test_verified_vector_mba_and_tail_sizes(tmp_path):
    params = ("x", "y", "z")
    src = parse_expression("(((x^y)*z)+(2*((x&y)*z)))-(y*z)", params)
    opt, trace, proof, base_so, opt_so = build_verified_vector_pair(src, params, tmp_path / "mba_sub")
    assert proof["verdict"] == "PASS"
    assert opt != src
    assert Path(base_so).exists() and Path(opt_so).exists()

    lib_b = ctypes.CDLL(str(base_so))
    lib_o = ctypes.CDLL(str(opt_so))
    rng = np.random.default_rng(12345)

    # Test empty, sub-vector tail (<8), exact vector (8), and multi-vector + tail (67, 515)
    for n in (0, 1, 7, 8, 9, 67, 515):
        ax = rng.integers(-100000, 100000, size=n, dtype=np.int32)
        ay = rng.integers(-100000, 100000, size=n, dtype=np.int32)
        az = rng.integers(-100000, 100000, size=n, dtype=np.int32)
        ob = np.full(n, -999, dtype=np.int32)
        oo = np.full(n, -999, dtype=np.int32)
        lib_b._mlir_ciface_kernel(ctypes.byref(_ref(ax)), ctypes.byref(_ref(ay)), ctypes.byref(_ref(az)), ctypes.byref(_ref(ob)))
        lib_o._mlir_ciface_kernel(ctypes.byref(_ref(ax)), ctypes.byref(_ref(ay)), ctypes.byref(_ref(az)), ctypes.byref(_ref(oo)))
        assert np.array_equal(ob, oo)
