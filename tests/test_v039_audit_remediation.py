import ctypes
import json
import subprocess
import sys
import numpy as np

from frontend.c_extractor import inspect_c_function_clang_ast
from frontend.gemm_avx512 import (
    MemRef2D,
    build_verified_float_generalized_gemm_avx512,
    build_verified_packed_b_gemm_f64_avx512,
    descriptor2d,
    prove_panel_packing_bijection,
)
from verifier.ir_translation_validator import validate_compiled_kernel_against_c

def test_task01_ieee754_zero_ulp_bit_exact_single_k_block(tmp_path):
    M, N, K = 16, 32, 32
    rng = np.random.default_rng(901)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float64)
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64)
    alpha, beta = np.float64(1.25), np.float64(-0.75)

    proof, so = build_verified_float_generalized_gemm_avx512(tmp_path, dtype="f64", mc=32, kc=64, nc=32)
    assert proof["verdict"] == "PASS"
    assert proof["ieee754_bit_exact_for_k_le_kc"] is True

    lib = ctypes.CDLL(str(so))
    fn = lib._mlir_ciface_gemm_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3 + [ctypes.c_double, ctypes.c_double]
    C_avx = C0.copy()
    mA, mB, mC = descriptor2d(A), descriptor2d(B), descriptor2d(C_avx)
    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), float(alpha), float(beta))

    C_ref = C0 * beta
    for i in range(M):
        for j in range(N):
            acc = np.float64(0.0)
            for k in range(K):
                acc = acc + (A[i, k] * B[k, j])
            C_ref[i, j] = C_ref[i, j] + (alpha * acc)
    assert np.array_equal(C_avx.view(np.uint64), C_ref.view(np.uint64))

def test_task02_task03_task04_native_c_abi_clang_ast_and_ir_tv(tmp_path):
    c_src = """
    void dgemm_native_test(const double * restrict A, const double * restrict B, double * restrict C,
                           int M, int N, int K, double alpha, double beta) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += A[i * K + k] * B[k * N + j];
                }
                C[i * N + j] = alpha * acc + beta * C[i * N + j];
            }
        }
    }
    """
    ast_info = inspect_c_function_clang_ast(c_src, "dgemm_native_test")
    assert ast_info is not None
    assert ast_info["parser"] == "clang-22-ast-json"
    assert len(ast_info["pointer_params"]) == 3
    assert ast_info["for_loop_count"] == 3

    c_file = tmp_path / "dgemm.c"
    c_file.write_text(c_src)
    out_so = tmp_path / "dgemm.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(c_file), "--func", "dgemm_native_test", "-o", str(out_so)],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["z3_proof"]["artifact_translation_validation"]["verdict"] == "PASS"

    # Link & run pure C caller with standard double* pointers (no MemRef2D!)
    caller_c = tmp_path / "caller.c"
    caller_bin = tmp_path / "caller"
    caller_c.write_text(
        '#include "dgemm.h"\n'
        '#include <math.h>\n'
        'int main(void) {\n'
        '    double A[4] = {1.0, 2.0, 3.0, 4.0};\n'
        '    double B[4] = {5.0, 6.0, 7.0, 8.0};\n'
        '    double C[4] = {1.0, 1.0, 1.0, 1.0};\n'
        '    dgemm_native_test(A, B, C, 2, 2, 2, 2.0, 3.0);\n'
        '    return fabs(C[0] - (2.0 * 19.0 + 3.0)) < 1e-12 ? 0 : 1;\n'
        '}\n'
    )
    subprocess.run(["clang-22", str(caller_c), str(out_so), f"-Wl,-rpath,{tmp_path}", "-lm", "-o", str(caller_bin)], check=True)
    subprocess.run([str(caller_bin)], check=True)

    # Negative test: corrupt kernel must fail translation validation
    bad_c = tmp_path / "bad.c"
    bad_so = tmp_path / "bad.so"
    bad_c.write_text(
        "#include <stdint.h>\n"
        "void dgemm_native_test(const double *A, const double *B, double *C, int64_t M, int64_t N, int64_t K, double alpha, double beta) {\n"
        "    C[0] = 999999.0;\n"
        "}\n"
    )
    subprocess.run(["clang-22", "-O2", "-shared", "-fPIC", str(bad_c), "-o", str(bad_so)], check=True)
    tv_bad = validate_compiled_kernel_against_c(c_src, "dgemm_native_test", bad_so, kernel_kind="gemm", dtype="f64", generalized=True)
    assert tv_bad["verdict"] == "FAIL"

def test_task05_packed_b_gemm_bijection_and_tails(tmp_path):
    bp = prove_panel_packing_bijection(nr=16)
    assert bp["verdict"] == "PASS"
    assert bp["packing_bijection_proven"] is True

    proof, so = build_verified_packed_b_gemm_f64_avx512(tmp_path, mc=32, kc=32, nc=32)
    assert proof["verdict"] == "PASS"
    M, N, K = 69, 83, 37
    rng = np.random.default_rng(905)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float64)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float64)
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64)
    C_out = C0.copy()

    lib = ctypes.CDLL(str(so))
    fn = lib._mlir_ciface_gemm_packed_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3 + [ctypes.c_double, ctypes.c_double]
    mA, mB, mC = descriptor2d(A), descriptor2d(B), descriptor2d(C_out)
    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), 1.75, -0.25)
    np.testing.assert_allclose(C_out, 1.75 * (A @ B) - 0.25 * C0, rtol=1e-11, atol=1e-11)
