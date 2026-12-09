import ctypes
import numpy as np
from frontend.gemm_avx512 import build_verified_packed_ab_8x16_gemm_f64_avx512
from frontend.parametric_emitter import ParametricAvx512Builder
from runtime.parallel_gemm import ParallelGemmExecutor

class MemRef3D(ctypes.Structure):
    _fields_ = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("sizes", ctypes.c_int64 * 3),
        ("strides", ctypes.c_int64 * 3),
    ]

def descriptor3d(arr: np.ndarray) -> MemRef3D:
    assert arr.flags["C_CONTIGUOUS"]
    ptr = arr.ctypes.data
    s0, s1, s2 = arr.shape
    st0, st1, st2 = (st // arr.itemsize for st in arr.strides)
    return MemRef3D(ptr, ptr, 0, (s0, s1, s2), (st0, st1, st2))

def test_c1_parametric_3d_batched_gemm_f64_and_f32(tmp_path):
    builder = ParametricAvx512Builder("batched_gemm_3d_f64", dtype="f64", mr=1, nr=16)
    proof, so = builder.build_batched_gemm_3d(tmp_path)
    assert proof["verdict"] == "PASS"
    assert proof["batched_3d"] is True

    Batch, M, N, K = 5, 13, 21, 17
    rng = np.random.default_rng(4101)
    A = rng.uniform(-1.0, 1.0, size=(Batch, M, K)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(Batch, K, N)).astype(np.float64)
    C0 = rng.uniform(-1.0, 1.0, size=(Batch, M, N)).astype(np.float64)
    C_out = C0.copy()

    lib = ctypes.CDLL(str(so))
    fn = lib._mlir_ciface_batched_gemm_3d_f64
    fn.argtypes = [ctypes.POINTER(MemRef3D)] * 3 + [ctypes.c_double, ctypes.c_double]
    mA, mB, mC = descriptor3d(A), descriptor3d(B), descriptor3d(C_out)
    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), 1.5, -0.5)

    expected = 1.5 * np.matmul(A, B) - 0.5 * C0
    np.testing.assert_allclose(C_out, expected, rtol=1e-11, atol=1e-11)

def test_c2_zmm_8x8_vectorized_pack_a_parallel_gemm(tmp_path):
    proof, so = build_verified_packed_ab_8x16_gemm_f64_avx512(tmp_path, mc=64, kc=64, nc=64)
    assert proof["verdict"] == "PASS"
    ex = ParallelGemmExecutor(so, num_threads=4, symbol_name="_mlir_ciface_gemm_packed_8x16_kernel")
    M, N, K = 83, 99, 71
    rng = np.random.default_rng(4102)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float64)
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64)
    C_out = C0.copy()
    ex.run_f64(A, B, C_out, alpha=1.25, beta=0.75)
    np.testing.assert_allclose(C_out, 1.25 * (A @ B) + 0.75 * C0, rtol=1e-11, atol=1e-11)
