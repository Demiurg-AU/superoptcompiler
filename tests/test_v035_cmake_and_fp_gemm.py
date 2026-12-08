import ctypes
import json
import shutil
import subprocess
import sys
import numpy as np

from frontend.c_extractor import detect_c_gemm_2d
from frontend.gemm_avx512 import (
    MemRef2D,
    build_verified_float_generalized_gemm_avx512,
    descriptor2d,
    prove_float_generalized_gemm,
)

def test_z3_ieee754_float_generalized_gemm_proofs():
    p32 = prove_float_generalized_gemm(dtype="f32", mc=64, kc=64, nc=64)
    assert p32["verdict"] == "PASS"
    assert p32["ieee754_bit_exact"] is True
    assert p32["vector_lanes"] == 16
    assert p32["tile_nr"] == 32

    p64 = prove_float_generalized_gemm(dtype="f64", mc=64, kc=64, nc=64)
    assert p64["verdict"] == "PASS"
    assert p64["ieee754_bit_exact"] is True
    assert p64["vector_lanes"] == 8
    assert p64["tile_nr"] == 16

def test_float32_and_float64_gemm_avx512_execution_with_tails(tmp_path):
    # 1. Test f32 (4x32 micro-tile) on non-multiple shape 37x67x29
    M32, N32, K32 = 37, 67, 29
    alpha32, beta32 = np.float32(1.75), np.float32(-0.5)
    proof32, so32 = build_verified_float_generalized_gemm_avx512(tmp_path / "f32", dtype="f32", mc=32, kc=32, nc=64)
    assert proof32["verdict"] == "PASS"

    rng = np.random.default_rng(123)
    A32 = rng.uniform(-2.0, 2.0, size=(M32, K32)).astype(np.float32)
    B32 = rng.uniform(-2.0, 2.0, size=(K32, N32)).astype(np.float32)
    C32_init = rng.uniform(-2.0, 2.0, size=(M32, N32)).astype(np.float32)
    C32_out = C32_init.copy()

    lib32 = ctypes.CDLL(str(so32))
    fn32 = lib32._mlir_ciface_gemm_kernel
    fn32.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.c_float, ctypes.c_float]
    fn32.restype = None

    mA32, mB32, mC32 = descriptor2d(A32), descriptor2d(B32), descriptor2d(C32_out)
    fn32(ctypes.byref(mA32), ctypes.byref(mB32), ctypes.byref(mC32), float(alpha32), float(beta32))
    expected32 = alpha32 * (A32 @ B32) + beta32 * C32_init
    np.testing.assert_allclose(C32_out, expected32, rtol=1e-5, atol=1e-5)

    # 2. Test f64 (4x16 micro-tile) on non-multiple shape 37x53x29
    M64, N64, K64 = 37, 53, 29
    alpha64, beta64 = np.float64(2.25), np.float64(0.75)
    proof64, so64 = build_verified_float_generalized_gemm_avx512(tmp_path / "f64", dtype="f64", mc=32, kc=32, nc=32)
    assert proof64["verdict"] == "PASS"

    A64 = rng.uniform(-2.0, 2.0, size=(M64, K64)).astype(np.float64)
    B64 = rng.uniform(-2.0, 2.0, size=(K64, N64)).astype(np.float64)
    C64_init = rng.uniform(-2.0, 2.0, size=(M64, N64)).astype(np.float64)
    C64_out = C64_init.copy()

    lib64 = ctypes.CDLL(str(so64))
    fn64 = lib64._mlir_ciface_gemm_kernel
    fn64.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.c_double, ctypes.c_double]
    fn64.restype = None

    mA64, mB64, mC64 = descriptor2d(A64), descriptor2d(B64), descriptor2d(C64_out)
    fn64(ctypes.byref(mA64), ctypes.byref(mB64), ctypes.byref(mC64), float(alpha64), float(beta64))
    expected64 = alpha64 * (A64 @ B64) + beta64 * C64_init
    np.testing.assert_allclose(C64_out, expected64, rtol=1e-12, atol=1e-12)

def test_cmake_vcpkg_bridge_and_f64_cli_end_to_end(tmp_path):
    c_file = tmp_path / "dgemm.c"
    c_file.write_text("""
    void dgemm_ab(const double * restrict A, const double * restrict B, double * restrict C,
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
    """)
    det = detect_c_gemm_2d(c_file.read_text(), "dgemm_ab")
    assert det is not None and det["dtype"] == "f64" and det["generalized"] is True

    out_so = tmp_path / "build" / "dgemm.so"
    cmake_pkg_dir = tmp_path / "cmake_pkg"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "runtime.cli",
            "optimize-c",
            str(c_file),
            "--func",
            "dgemm_ab",
            "-o",
            str(out_so),
            "--cmake-dir",
            str(cmake_pkg_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["auto_detected_pattern"] == "2D_GEMM_F64_GENERALIZED_ALPHA_BETA_AVX512"
    assert "cmake_package" in res
    assert res["cmake_package"]["cmake_target"] == "SuperOptKernels::dgemm_ab"

    assert (cmake_pkg_dir / "vcpkg.json").is_file()
    assert (cmake_pkg_dir / "lib" / "cmake" / "SuperOptKernels" / "SuperOptKernelsConfig.cmake").is_file()
    assert (cmake_pkg_dir / "lib" / "libdgemm_ab.so").is_file()

    # Verify real CMake find_package() consumer project
    if shutil.which("cmake"):
        consumer_src = tmp_path / "consumer"
        consumer_bld = tmp_path / "consumer_build"
        consumer_src.mkdir()
        (consumer_src / "main.c").write_text('#include "dgemm.h"\nint main(void) { return _mlir_ciface_gemm_kernel != 0 ? 0 : 1; }\n')
        (consumer_src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(consumer C)\n"
            "find_package(SuperOptKernels REQUIRED)\n"
            "add_executable(app main.c)\n"
            "target_link_libraries(app PRIVATE SuperOptKernels::dgemm_ab)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(consumer_src), "-B", str(consumer_bld), f"-DCMAKE_PREFIX_PATH={cmake_pkg_dir}"],
            check=True,
            capture_output=True,
        )
        subprocess.run(["cmake", "--build", str(consumer_bld)], check=True, capture_output=True)
        subprocess.run([str(consumer_bld / "app")], check=True)
