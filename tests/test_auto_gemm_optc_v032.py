import ctypes
import json
import subprocess
import sys
import numpy as np
from frontend.c_extractor import detect_c_gemm_2d
from frontend.gemm_avx512 import MemRef2D, descriptor2d

def test_detect_c_gemm_2d_variants():
    c1 = """
    #include <stdint.h>
    void matmul_acc(const uint64_t * restrict A, const uint64_t * restrict B, uint64_t * restrict C, int M, int N, int K) {
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
          uint64_t acc = 0;
          for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
          C[i * N + j] = acc;
        }
    }
    """
    info1 = detect_c_gemm_2d(c1, "matmul_acc")
    assert info1 is not None
    assert info1["pattern"] == "2D_GEMM_CACHE_BLOCKED_AVX512"
    assert info1["buffers"] == ["A", "B", "C"]

    c2 = """
    #include <stdint.h>
    void matmul_inplace(const uint64_t * restrict X, const uint64_t * restrict Y, uint64_t * restrict Z, int M, int N, int K) {
      for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c)
          for (int p = 0; p < K; ++p)
            Z[r * N + c] += X[r * K + p] * Y[p * N + c];
    }
    """
    info2 = detect_c_gemm_2d(c2, "matmul_inplace")
    assert info2 is not None
    assert info2["buffers"] == ["X", "Y", "Z"]

def test_cli_optimize_c_auto_gemm_execution(tmp_path):
    c_src = tmp_path / "plain_matmul.c"
    c_src.write_text(
        "#include <stdint.h>\n"
        "void matmul_plain(const uint64_t * restrict A, const uint64_t * restrict B, uint64_t * restrict C, int M, int N, int K) {\n"
        "  for (int i = 0; i < M; ++i)\n"
        "    for (int j = 0; j < N; ++j) {\n"
        "      uint64_t sum = 0;\n"
        "      for (int k = 0; k < K; ++k) sum += A[i * K + k] * B[k * N + j];\n"
        "      C[i * N + j] = sum;\n"
        "    }\n"
        "}\n"
    )
    so_path = tmp_path / "auto_gemm.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(c_src), "--func", "matmul_plain", "-o", str(so_path)],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["verdict"] == "PASS"
    assert payload["auto_detected_pattern"] == "2D_GEMM_CACHE_BLOCKED_AVX512"
    assert payload["z3_proof"]["prefetch_enabled"] is True
    assert payload["hardware_mca"]["verdict"] == "PASS"

    cert = json.loads((tmp_path / "auto_gemm.so.cert.json").read_text())
    assert cert["auto_detected_pattern"] == "2D_GEMM_CACHE_BLOCKED_AVX512"

    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_gemm_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3
    fn.restype = None

    rng = np.random.default_rng(128)
    A = rng.integers(0, 50, size=(128, 128), dtype=np.uint64)
    B = rng.integers(0, 50, size=(128, 128), dtype=np.uint64)
    C = np.zeros((128, 128), dtype=np.uint64)
    fn(ctypes.byref(descriptor2d(A)), ctypes.byref(descriptor2d(B)), ctypes.byref(descriptor2d(C)))
    np.testing.assert_array_equal(C, A @ B)
