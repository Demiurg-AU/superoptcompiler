import ctypes
import json
import shutil
import subprocess
import sys
import numpy as np

from frontend.c_extractor import detect_c_kernel_via_clang_ast
from frontend.gemm_avx512 import build_verified_packed_ab_8x16_gemm_f64_avx512
from runtime.parallel_gemm import ParallelGemmExecutor

def test_r2_task01_clang_ast_64bit_int64_abi(tmp_path):
    c64_src = """
    #include <stdint.h>
    void dgemm_i64_cli(const double * restrict A, const double * restrict B, double * restrict C,
                       int64_t M, int64_t N, int64_t K, double alpha, double beta) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
                C[i * N + j] = alpha * acc + beta * C[i * N + j];
            }
        }
    }
    """
    det = detect_c_kernel_via_clang_ast(c64_src, "dgemm_i64_cli")
    assert det is not None
    assert det["parser"] == "clang-22-ast-json"
    assert det["dim_bits"] == 64
    assert det["dtype"] == "f64"

    cf = tmp_path / "dgemm64.c"
    cf.write_text(c64_src)
    so = tmp_path / "dgemm64.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(cf), "--func", "dgemm_i64_cli", "-o", str(so)],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert [131, 135, 133] in res["z3_proof"]["artifact_translation_validation"]["boundary_shapes_verified"]
    assert "int64_t M, int64_t N, int64_t K" in so.with_suffix(".h").read_text()

    lib = ctypes.CDLL(str(so))
    fn = lib.dgemm_i64_cli
    fn.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_double, ctypes.c_double]
    A = np.full((12, 12), 2.0, dtype=np.float64)
    B = np.full((12, 12), 3.0, dtype=np.float64)
    C = np.full((12, 12), 5.0, dtype=np.float64)
    fn(A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 12, 12, 12, 2.0, 4.0)
    np.testing.assert_allclose(C, 2.0 * (12 * 6.0) + 4.0 * 5.0)

def test_r2_task02_unified_rust_ffi_f64_native_abi(tmp_path):
    c_src = """
    void f64_gemm_rust(const double * restrict A, const double * restrict B, double * restrict C,
                       int M, int N, int K, double alpha, double beta) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
                C[i * N + j] = alpha * acc + beta * C[i * N + j];
            }
        }
    }
    """
    cf = tmp_path / "f64_rust.c"
    cf.write_text(c_src)
    crate_dir = tmp_path / "rust_f64_crate"
    proc = subprocess.run(
        [
            sys.executable, "-m", "runtime.cli", "optimize-c", str(cf),
            "--func", "f64_gemm_rust", "-o", str(tmp_path / "f64_rust.so"),
            "--rust-crate-dir", str(crate_dir),
        ],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["rust_crate"]["verdict"] == "PASS"
    assert res["rust_crate"]["dtype"] == "f64"
    assert res["rust_crate"]["symbol_name"] == "f64_gemm_rust"

    if shutil.which("cargo"):
        lib_rs = crate_dir / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_f64_rust_native_abi() {\n"
            + "        let a = vec![1.0f64, 2.0, 3.0, 4.0];\n"
            + "        let b = vec![5.0f64, 6.0, 7.0, 8.0];\n"
            + "        let mut c = vec![1.0f64, 2.0, 3.0, 4.0];\n"
            + "        invoke_verified(&a, &b, &mut c, 2, 2, 2, 2.0, 3.0).unwrap();\n"
            + "        assert!((c[0] - (2.0 * 19.0 + 3.0)).abs() < 1e-12);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(crate_dir), check=True, capture_output=True, text=True)

def test_r2_task04_8x16_packed_ab_parallel_with_tails(tmp_path):
    proof, so = build_verified_packed_ab_8x16_gemm_f64_avx512(tmp_path, mc=64, kc=64, nc=64)
    assert proof["verdict"] == "PASS"
    assert proof["register_tile_8x16"] is True
    assert proof["l1_stack_bytes"] == 65536

    ex = ParallelGemmExecutor(so, num_threads=4, symbol_name="_mlir_ciface_gemm_packed_8x16_kernel")
    M, N, K = 73, 85, 67
    rng = np.random.default_rng(4040)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float64)
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64)
    C_out = C0.copy()
    ex.run_f64(A, B, C_out, alpha=1.25, beta=-0.5)
    np.testing.assert_allclose(C_out, 1.25 * (A @ B) - 0.5 * C0, rtol=1e-11, atol=1e-11)

def test_section_b1_alive2_llvm_ir_translation_verifier(tmp_path):
    from verifier.ir_translation_validator import verify_llvm_ir_pass_with_alive2
    src = tmp_path / "src.ll"
    opt = tmp_path / "opt.ll"
    bad = tmp_path / "bad.ll"
    src.write_text("define i64 @f(i64 %x) {\n  %a = add i64 %x, %x\n  ret i64 %a\n}\n")
    opt.write_text("define i64 @f(i64 %x) {\n  %a = shl i64 %x, 1\n  ret i64 %a\n}\n")
    bad.write_text("define i64 @f(i64 %x) {\n  %a = add i64 %x, 1\n  ret i64 %a\n}\n")
    assert verify_llvm_ir_pass_with_alive2(src, opt)["verdict"] == "PASS"
    assert verify_llvm_ir_pass_with_alive2(src, bad)["verdict"] == "FAIL"
