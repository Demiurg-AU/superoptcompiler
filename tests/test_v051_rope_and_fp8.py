import ctypes
import json
import shutil
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from frontend.fp8_avx512 import build_fp8_lut_f32, prove_fp8_dequant_finiteness, quantize_f32_to_fp8_u8
from frontend.rope_avx512 import prove_rope_isometry

def test_z3_rope_isometry_and_fp8_finiteness():
    assert prove_rope_isometry("f64")["rotary_isometry_l2_preserved"] is True
    assert prove_rope_isometry("bf16")["bf16_to_f32_exact_embedding"] is True
    p43 = prove_fp8_dequant_finiteness("e4m3")
    assert p43["verdict"] == "PASS" and p43["max_representable_abs"] == 448.0
    p52 = prove_fp8_dequant_finiteness("e5m2")
    assert p52["verdict"] == "PASS" and p52["max_representable_abs"] == 57344.0

def test_cli_rope_4d_and_fp8_gemm_with_rust_ffi(tmp_path):
    # 1. RoPE 4D f64 + Rust crate
    rope_so = tmp_path / "rope_f64.so"
    rope_crate = tmp_path / "rust_rope"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-rope", "--dtype", "f64", "--func", "rope_f64_c", "-o", str(rope_so), "--rust-crate-dir", str(rope_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p1.stdout)["rust_crate"]["verdict"] == "PASS"

    lib1 = ctypes.CDLL(str(rope_so))
    fn1 = lib1.rope_f64_c
    fn1.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 4

    B, H, S, D = 2, 3, 17, 24
    rng = np.random.default_rng(5101)
    X = rng.uniform(-2.0, 2.0, size=(B, H, S, D)).astype(np.float64)
    angles = rng.uniform(-np.pi, np.pi, size=(S, D // 2)).astype(np.float64)
    Cos = np.cos(angles)
    Sin = np.sin(angles)
    Out = np.zeros_like(X)

    fn1(
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Cos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Sin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B, H, S, D,
    )

    x_even, x_odd = X[..., 0::2], X[..., 1::2]
    exp_out = np.empty_like(X)
    exp_out[..., 0::2] = x_even * Cos - x_odd * Sin
    exp_out[..., 1::2] = x_even * Sin + x_odd * Cos
    np.testing.assert_allclose(Out, exp_out, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sum(Out ** 2, axis=-1), np.sum(X ** 2, axis=-1), rtol=1e-12, atol=1e-12)

    # 2. RoPE 4D bf16
    rope16_so = tmp_path / "rope_bf16.so"
    subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-rope", "--dtype", "bf16", "--func", "rope_bf16_c", "-o", str(rope16_so)],
        capture_output=True, text=True, check=True,
    )
    lib1b = ctypes.CDLL(str(rope16_so))
    fn1b = lib1b.rope_bf16_c
    fn1b.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 4 + [ctypes.c_int] * 4
    X16 = float32_to_bf16_u16(X.astype(np.float32))
    C16 = float32_to_bf16_u16(Cos.astype(np.float32))
    S16 = float32_to_bf16_u16(Sin.astype(np.float32))
    O16 = np.zeros_like(X16)
    fn1b(
        X16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        C16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        S16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        O16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        B, H, S, D,
    )
    np.testing.assert_allclose(bf16_u16_to_float32(O16), exp_out.astype(np.float32), rtol=2e-2, atol=2e-2)

    # 3. FP8 E4M3 -> FP32 Dequant-GEMM + Rust crate
    fp8_so = tmp_path / "fp8_e4m3.so"
    fp8_crate = tmp_path / "rust_fp8"
    p3 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-fp8", "--fmt", "e4m3", "--func", "fp8_e4m3_c", "-o", str(fp8_so), "--rust-crate-dir", str(fp8_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p3.stdout)["rust_crate"]["verdict"] == "PASS"

    lib3 = ctypes.CDLL(str(fp8_so))
    fn3 = lib3.fp8_e4m3_c
    fn3.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]

    M, N, K = 23, 35, 29
    A_f32 = rng.uniform(-3.0, 3.0, size=(M, K)).astype(np.float32)
    B_f32 = rng.uniform(-3.0, 3.0, size=(K, N)).astype(np.float32)
    A_u8, sc_a = quantize_f32_to_fp8_u8(A_f32, "e4m3")
    B_u8, sc_b = quantize_f32_to_fp8_u8(B_f32, "e4m3")
    lut = build_fp8_lut_f32("e4m3")
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float32)
    C_out = C0.copy()
    alpha = float(sc_a * sc_b)
    beta = 0.25

    fn3(
        A_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        B_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        C_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lut.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M, N, K, alpha, beta,
    )
    expected_fp8 = alpha * (lut[A_u8] @ lut[B_u8]) + beta * C0
    np.testing.assert_allclose(C_out, expected_fp8, rtol=1e-5, atol=1e-5)

    if shutil.which("cargo"):
        lib_rs = fp8_crate / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_fp8_gemm() {\n"
            + "        let mut lut = [0.0f32; 256];\n"
            + "        lut[0x38] = 1.0f32;\n"
            + "        let a = vec![0x38u8; 4 * 8];\n"
            + "        let b = vec![0x38u8; 8 * 4];\n"
            + "        let mut c = vec![0.0f32; 4 * 4];\n"
            + "        invoke_verified(&a, &b, &mut c, &lut, 4, 4, 8, 1.0, 0.0).unwrap();\n"
            + "        assert!((c[0] - 8.0).abs() < 1e-6);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(fp8_crate), check=True, capture_output=True, text=True)
