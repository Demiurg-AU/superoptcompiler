import ctypes
import json
import shutil
import subprocess
import sys
import numpy as np

from frontend.c_extractor import detect_c_tensor_kernel
from frontend.gemm_avx512 import (
    MemRef2D,
    build_verified_float_generalized_gemm_avx512,
    build_verified_generalized_gemm_avx512,
    descriptor2d,
)
from frontend.tensor_kernels_avx512 import (
    build_verified_conv2d_bias_relu_avx512,
    prove_conv2d_bias_relu_f64,
)
from runtime.parallel_gemm import ParallelGemmExecutor, prove_row_partition_race_free

def test_fused_conv2d_bias_relu_proof_and_execution(tmp_path):
    proof = prove_conv2d_bias_relu_f64()
    assert proof["verdict"] == "PASS"
    assert proof["fused_ops"] == list(("conv2d", "add_bias", "relu"))

    _, so_path = build_verified_conv2d_bias_relu_avx512(tmp_path)
    Hin, Win, Kh, Kw = 23, 31, 3, 3
    Hout, Wout = Hin - Kh + 1, Win - Kw + 1
    bias = -0.35

    rng = np.random.default_rng(303)
    Img = rng.uniform(-1.5, 1.5, size=(Hin, Win)).astype(np.float64)
    Ker = rng.uniform(-1.0, 1.0, size=(Kh, Kw)).astype(np.float64)
    Out = np.zeros((Hout, Wout), dtype=np.float64)

    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_conv2d_bias_relu_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.c_double, ctypes.POINTER(MemRef2D)]
    fn.restype = None

    mIn, mK, mOut = descriptor2d(Img), descriptor2d(Ker), descriptor2d(Out)
    fn(ctypes.byref(mIn), ctypes.byref(mK), bias, ctypes.byref(mOut))

    expected = np.zeros((Hout, Wout), dtype=np.float64)
    for oh in range(Hout):
        for ow in range(Wout):
            val = np.sum(Img[oh : oh + Kh, ow : ow + Kw] * Ker) + bias
            expected[oh, ow] = max(0.0, val)
    np.testing.assert_allclose(Out, expected, rtol=1e-12, atol=1e-12)

def test_parallel_multithreaded_gemm_race_free(tmp_path):
    rp = prove_row_partition_race_free(num_threads=4)
    assert rp["verdict"] == "PASS"
    assert rp["race_free_proven"] is True

    _, so_f64 = build_verified_float_generalized_gemm_avx512(tmp_path / "f64", dtype="f64", mc=64, kc=64, nc=64)
    exec_f64 = ParallelGemmExecutor(so_f64, num_threads=4)

    M, N, K = 131, 129, 67
    alpha, beta = 1.5, -0.25
    rng = np.random.default_rng(404)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float64)
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64)
    C_par = C0.copy()

    exec_f64.run_f64(A, B, C_par, alpha=alpha, beta=beta)
    expected = alpha * (A @ B) + beta * C0
    np.testing.assert_allclose(C_par, expected, rtol=1e-11, atol=1e-11)

def test_cli_fused_conv_and_rust_ffi_crate_export(tmp_path):
    c_file = tmp_path / "fused_and_gemm.c"
    c_file.write_text("""
    #include <stdint.h>
    void fused_conv_relu(const double * restrict In, const double * restrict K, double * restrict Out,
                         int Hout, int Wout, int Win, int Kh, int Kw, double bias) {
        for (int oh = 0; oh < Hout; ++oh) {
            for (int ow = 0; ow < Wout; ++ow) {
                double acc = bias;
                for (int kh = 0; kh < Kh; ++kh) {
                    for (int kw = 0; kw < Kw; ++kw) {
                        acc += In[(oh + kh) * Win + (ow + kw)] * K[kh * Kw + kw];
                    }
                }
                Out[oh * Wout + ow] = acc > 0.0 ? acc : 0.0;
            }
        }
    }
    void gemm_u64_ab(const uint64_t * restrict A, const uint64_t * restrict B, uint64_t * restrict C,
                     uint64_t M, uint64_t N, uint64_t K, uint64_t alpha, uint64_t beta) {
        for (uint64_t i = 0; i < M; ++i) {
            for (uint64_t j = 0; j < N; ++j) {
                uint64_t acc = 0;
                for (uint64_t k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
                C[i * N + j] = alpha * acc + beta * C[i * N + j];
            }
        }
    }
    """)
    det = detect_c_tensor_kernel(c_file.read_text(), "fused_conv_relu")
    assert det is not None and det["kernel_kind"] == "conv2d_bias_relu"

    # 1. Verify fused conv CLI
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(c_file), "--func", "fused_conv_relu", "-o", str(tmp_path / "fused.so")],
        capture_output=True, text=True, check=True,
    )
    r1 = json.loads(p1.stdout)
    assert r1["auto_detected_pattern"] == "2D_FUSED_CONV2D_BIAS_RELU_F64_AVX512"

    # 2. Verify Rust FFI crate export & compile/run with cargo test
    crate_dir = tmp_path / "rust_gemm_crate"
    p2 = subprocess.run(
        [
            sys.executable, "-m", "runtime.cli", "optimize-c", str(c_file),
            "--func", "gemm_u64_ab", "-o", str(tmp_path / "gemm.so"),
            "--rust-crate-dir", str(crate_dir),
        ],
        capture_output=True, text=True, check=True,
    )
    r2 = json.loads(p2.stdout)
    assert r2["rust_crate"]["verdict"] == "PASS"
    assert (crate_dir / "Cargo.toml").is_file()
    assert (crate_dir / "src" / "lib.rs").is_file()

    if shutil.which("cargo"):
        lib_rs = crate_dir / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_ffi_gemm_execution() {\n"
            + "        let a = vec![1u64, 2, 3, 4];\n        let b = vec![5u64, 6, 7, 8];\n        let mut c = vec![10u64, 20, 30, 40];\n"
            + "        gemm_u64_verified(&a, &b, &mut c, 2, 2, 2, 2, 3).unwrap();\n"
            + "        assert_eq!(c, vec![2 * 19 + 30, 2 * 22 + 60, 2 * 43 + 90, 2 * 50 + 120]);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(crate_dir), check=True, capture_output=True, text=True)
