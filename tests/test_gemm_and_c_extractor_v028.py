import ctypes
import numpy as np
import pytest
from frontend.c_extractor import compile_c_source_avx512
from frontend.array_compiler import descriptor
from frontend.gemm_avx512 import build_verified_gemm_avx512, descriptor2d

def test_c_source_extractor_end_to_end(tmp_path):
    c_code = """
    #include <stdint.h>
    #include <stddef.h>
    void kernel_c(const uint64_t * restrict x, const uint64_t * restrict y, const uint64_t * restrict z, uint64_t * restrict out, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            uint64_t mba = (((x[i] ^ y[i]) * z[i]) + (2ULL * ((x[i] & y[i]) * z[i]))) - (y[i] * z[i]);
            uint64_t maj = ((x[i] & y[i]) ^ (x[i] & z[i])) ^ (y[i] & z[i]);
            out[i] = (x[i] < y[i]) ? mba : maj;
        }
    }
    """
    _, opt_ast, params, proof, so_path = compile_c_source_avx512(c_code, "kernel_c", tmp_path / "c_ext")
    assert params == ("p0", "p1", "p2")
    assert proof["verdict"] == "PASS"

    rng = np.random.default_rng(202801)
    ax = rng.integers(0, 2**60, size=131, dtype=np.uint64)
    ay = rng.integers(0, 2**60, size=131, dtype=np.uint64)
    az = rng.integers(0, 2**60, size=131, dtype=np.uint64)
    out = np.zeros(131, dtype=np.uint64)
    fn = ctypes.CDLL(str(so_path))._mlir_ciface_kernel
    fn(ctypes.byref(descriptor(ax)), ctypes.byref(descriptor(ay)), ctypes.byref(descriptor(az)), ctypes.byref(descriptor(out)))
    expected = np.where(ax < ay, ax * az, (ax & ay) ^ (ax & az) ^ (ay & az))
    assert np.array_equal(out, expected)

@pytest.mark.parametrize("shape", [(0, 0, 0), (3, 11, 5), (4, 16, 8), (19, 37, 23), (64, 64, 64)])
def test_gemm_avx512_register_tiled(tmp_path, shape):
    M, N, K = shape
    proof, so_path = build_verified_gemm_avx512(tmp_path / f"gemm_{M}x{N}x{K}")
    assert proof["verdict"] == "PASS"

    rng = np.random.default_rng(202802 + M + N)
    A = rng.integers(0, 2**32, size=(M, K), dtype=np.uint64)
    B = rng.integers(0, 2**32, size=(K, N), dtype=np.uint64)
    C0 = rng.integers(0, 2**32, size=(M, N), dtype=np.uint64)
    C = C0.copy()

    fn = ctypes.CDLL(str(so_path))._mlir_ciface_gemm_kernel
    fn(ctypes.byref(descriptor2d(A)), ctypes.byref(descriptor2d(B)), ctypes.byref(descriptor2d(C)))
    expected = C0 + (A @ B)
    assert np.array_equal(C, expected)
