import ctypes
import json
import subprocess
import sys
import numpy as np
import pytest
from frontend.vnni_int8_avx512 import prove_int8_vnni_no_overflow

def test_z3_int8_overflow_bound_and_rejection():
    p_ok = prove_int8_vnni_no_overflow(max_k=131071)
    assert p_ok["verdict"] == "PASS"
    assert p_ok["int32_overflow_free"] is True
    with pytest.raises(ValueError, match="UNSAFE_INT8_REDUCTION_DEPTH"):
        prove_int8_vnni_no_overflow(max_k=131072)

def test_cli_int8_vnni_quantized_matmul_native_abi(tmp_path):
    c_src = """
    #include <stdint.h>
    void qgemm_i8_i32(const int8_t * restrict A, const int8_t * restrict B, int32_t * restrict C,
                      int M, int N, int K) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                int32_t sum = 0;
                for (int k = 0; k < K; ++k) {
                    sum += (int32_t)A[i * K + k] * (int32_t)B[k * N + j];
                }
                C[i * N + j] = sum;
            }
        }
    }
    """
    cf = tmp_path / "qgemm.c"
    cf.write_text(c_src)
    so = tmp_path / "qgemm.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(cf), "--func", "qgemm_i8_i32", "-o", str(so)],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["z3_proof"]["int32_overflow_free"] is True
    assert "void qgemm_i8_i32(const int8_t * restrict A" in so.with_suffix(".h").read_text()

    lib = ctypes.CDLL(str(so))
    fn = lib.qgemm_i8_i32
    fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.c_int]

    rng = np.random.default_rng(4242)
    M, N, K = 29, 37, 64
    A = rng.integers(-128, 128, size=(M, K), dtype=np.int8)
    B = rng.integers(-128, 128, size=(K, N), dtype=np.int8)
    C = np.zeros((M, N), dtype=np.int32)
    fn(A.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), B.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), C.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), M, N, K)
    np.testing.assert_array_equal(C, A.astype(np.int32) @ B.astype(np.int32))
