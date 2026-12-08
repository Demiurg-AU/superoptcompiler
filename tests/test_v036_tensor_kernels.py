import ctypes
import json
import subprocess
import sys
import numpy as np

from frontend.c_extractor import detect_c_tensor_kernel
from frontend.gemm_avx512 import MemRef2D, descriptor2d
from frontend.tensor_kernels_avx512 import (
    build_verified_conv2d_avx512,
    build_verified_transpose_2d_avx512,
    prove_conv2d_f64,
    prove_transpose_2d,
)

def test_z3_transpose_and_conv2d_proofs():
    pt = prove_transpose_2d(bm=16, bn=16)
    assert pt["verdict"] == "PASS"
    assert pt["bijection_proven"] is True

    pc = prove_conv2d_f64()
    assert pc["verdict"] == "PASS"
    assert pc["ieee754_bit_exact"] is True
    assert pc["bounds_safe"] is True

def test_transpose_2d_execution_with_tails(tmp_path):
    M, N = 37, 53
    proof, so_path = build_verified_transpose_2d_avx512(tmp_path, bm=16, bn=16)
    assert proof["verdict"] == "PASS"

    rng = np.random.default_rng(77)
    A = rng.uniform(-10.0, 10.0, size=(M, N)).astype(np.float64)
    B = np.zeros((N, M), dtype=np.float64)

    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_transpose_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
    fn.restype = None

    mA, mB = descriptor2d(A), descriptor2d(B)
    fn(ctypes.byref(mA), ctypes.byref(mB))
    np.testing.assert_array_equal(B, A.T)

def test_conv2d_avx512_execution_with_tails(tmp_path):
    Hin, Win, Kh, Kw = 23, 31, 3, 3
    Hout, Wout = Hin - Kh + 1, Win - Kw + 1
    proof, so_path = build_verified_conv2d_avx512(tmp_path)
    assert proof["verdict"] == "PASS"

    rng = np.random.default_rng(88)
    Img = rng.uniform(-1.0, 1.0, size=(Hin, Win)).astype(np.float64)
    Ker = rng.uniform(-1.0, 1.0, size=(Kh, Kw)).astype(np.float64)
    Out = np.zeros((Hout, Wout), dtype=np.float64)

    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_conv2d_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
    fn.restype = None

    mIn, mK, mOut = descriptor2d(Img), descriptor2d(Ker), descriptor2d(Out)
    fn(ctypes.byref(mIn), ctypes.byref(mK), ctypes.byref(mOut))

    expected = np.zeros((Hout, Wout), dtype=np.float64)
    for oh in range(Hout):
        for ow in range(Wout):
            expected[oh, ow] = np.sum(Img[oh : oh + Kh, ow : ow + Kw] * Ker)
    np.testing.assert_allclose(Out, expected, rtol=1e-12, atol=1e-12)

def test_cli_autodetect_transpose_and_conv2d_with_cmake(tmp_path):
    c_file = tmp_path / "kernels.c"
    c_file.write_text("""
    void transpose_mat(const double * restrict A, double * restrict B, int M, int N) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                B[j * M + i] = A[i * N + j];
            }
        }
    }
    void conv2d_valid(const double * restrict In, const double * restrict K, double * restrict Out,
                      int Hout, int Wout, int Win, int Kh, int Kw) {
        for (int oh = 0; oh < Hout; ++oh) {
            for (int ow = 0; ow < Wout; ++ow) {
                for (int kh = 0; kh < Kh; ++kh) {
                    for (int kw = 0; kw < Kw; ++kw) {
                        Out[oh * Wout + ow] += In[(oh + kh) * Win + (ow + kw)] * K[kh * Kw + kw];
                    }
                }
            }
        }
    }
    """)
    d1 = detect_c_tensor_kernel(c_file.read_text(), "transpose_mat")
    assert d1 is not None and d1["kernel_kind"] == "transpose_2d"
    d2 = detect_c_tensor_kernel(c_file.read_text(), "conv2d_valid")
    assert d2 is not None and d2["kernel_kind"] == "conv2d"

    out_so = tmp_path / "conv.so"
    cmake_dir = tmp_path / "cmake_conv"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "runtime.cli",
            "optimize-c",
            str(c_file),
            "--func",
            "conv2d_valid",
            "-o",
            str(out_so),
            "--cmake-dir",
            str(cmake_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["auto_detected_pattern"] == "2D_CONV_VALID_F64_AVX512"
    assert (cmake_dir / "vcpkg.json").is_file()
