import ctypes
import json
import math
import shutil
import subprocess
import sys
import numpy as np
from frontend.hadamard_mxfp4_avx512 import (
    MXFP4_E2M1_LUT,
    prove_hadamard_mxfp4_invariants,
    quantize_pack_mxfp4_u8,
    unpack_mxfp4_u8_to_f32,
)

def test_z3_hadamard_and_mxfp4_invariants():
    p = prove_hadamard_mxfp4_invariants()
    assert p["verdict"] == "PASS"
    assert p["hadamard_orthogonal_l2_preserved"] is True
    assert p["outlier_suppression_sqrt_n"] is True
    assert p["mxfp4_e2m1_all_16_codes_finite"] is True

def test_cli_hadamard_fwht_and_mxfp4_4bit_gemm_with_rust_ffi(tmp_path):
    # 1. Online Hadamard FWHT Rotation (D=64) -> 8x peak outlier reduction & L2 energy conservation
    fwht_so = tmp_path / "fwht.so"
    fwht_crate = tmp_path / "rust_fwht"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-hadamard-mxfp4", "--mode", "fwht", "--func", "fwht_c", "-o", str(fwht_so), "--rust-crate-dir", str(fwht_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p1.stdout)["rust_crate"]["verdict"] == "PASS"

    lib1 = ctypes.CDLL(str(fwht_so))
    fn1 = lib1.fwht_c
    fn1.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_double]

    Rows, D = 5, 64
    rng = np.random.default_rng(1201)
    X = rng.uniform(-1.0, 1.0, size=(Rows, D)).astype(np.float64)
    X[0, :] = 0.0
    X[0, 0] = 64.0  # Extreme outlier in channel 0
    Y = np.zeros_like(X)
    fn1(X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Rows, D, 1.0 / math.sqrt(D))

    # Row 0 outlier flattened from 64.0 to 64.0 / sqrt(64) = 8.0 across all 64 channels
    np.testing.assert_allclose(Y[0], np.full(D, 8.0), rtol=1e-12, atol=1e-12)
    # L2 energy preserved across every row
    np.testing.assert_allclose(np.sum(Y ** 2, axis=-1), np.sum(X ** 2, axis=-1), rtol=1e-12, atol=1e-12)

    # 2. Packed 4-bit MXFP4 (E2M1) GEMM: A[M, K] (packed [M, K//2]), B[K, N] -> BT_packed[N, K//2]
    mxfp4_so = tmp_path / "mxfp4.so"
    mxfp4_crate = tmp_path / "rust_mxfp4"
    p2 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-hadamard-mxfp4", "--mode", "mxfp4_gemm", "--func", "mxfp4_c", "-o", str(mxfp4_so), "--rust-crate-dir", str(mxfp4_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p2.stdout)["rust_crate"]["verdict"] == "PASS"

    lib2 = ctypes.CDLL(str(mxfp4_so))
    fn2 = lib2.mxfp4_c
    fn2.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]

    M, N, K = 13, 19, 32
    A_f32 = rng.uniform(-3.0, 3.0, size=(M, K)).astype(np.float32)
    B_f32 = rng.uniform(-3.0, 3.0, size=(K, N)).astype(np.float32)
    A_pack, sc_a = quantize_pack_mxfp4_u8(A_f32)
    BT_pack, sc_b = quantize_pack_mxfp4_u8(np.ascontiguousarray(B_f32.T))
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float32)
    C_out = C0.copy()
    alpha = float(sc_a * sc_b)
    beta = 0.5

    fn2(
        A_pack.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        BT_pack.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        C_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        MXFP4_E2M1_LUT.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M, N, K // 2, alpha, beta,
    )
    expected = alpha * (unpack_mxfp4_u8_to_f32(A_pack) @ unpack_mxfp4_u8_to_f32(BT_pack).T) + beta * C0
    np.testing.assert_allclose(C_out, expected, rtol=1e-5, atol=1e-5)

    if shutil.which("cargo"):
        lib_rs = mxfp4_crate / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_mxfp4() {\n"
            + "        let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];\n"
            + "        let a = vec![0x22u8; 2 * 4];\n"
            + "        let bt = vec![0x22u8; 3 * 4];\n"
            + "        let mut c = vec![0.0f32; 2 * 3];\n"
            + "        invoke_verified(&a, &bt, &mut c, &lut, 2, 3, 4, 1.0, 0.0).unwrap();\n"
            + "        assert!((c[0] - 8.0).abs() < 1e-6);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(mxfp4_crate), check=True, capture_output=True, text=True)
