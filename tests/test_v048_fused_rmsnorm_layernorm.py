import ctypes
import json
import shutil
import subprocess
import sys
import numpy as np
import pytest
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from frontend.fused_norm_avx512 import prove_norm_division_safety

def test_z3_norm_division_by_zero_proof_and_rejection():
    p_rms = prove_norm_division_safety(norm_kind="rmsnorm", dtype="f64", eps=1e-6)
    assert p_rms["verdict"] == "PASS" and p_rms["division_by_zero_free"] is True
    p_ln = prove_norm_division_safety(norm_kind="layernorm", dtype="bf16", eps=1e-5)
    assert p_ln["verdict"] == "PASS" and p_ln["bf16_to_f32_exact_embedding"] is True
    with pytest.raises(ValueError, match="NON_POSITIVE_EPSILON"):
        prove_norm_division_safety(norm_kind="rmsnorm", dtype="f64", eps=0.0)

def test_cli_fused_rmsnorm_f64_and_layernorm_bf16_with_rust_ffi(tmp_path):
    rms_so = tmp_path / "rmsnorm_f64.so"
    rms_crate = tmp_path / "rust_rms"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-norm", "--kind", "rmsnorm", "--dtype", "f64", "--eps", "1e-6", "--func", "rms_f64_c", "-o", str(rms_so), "--rust-crate-dir", str(rms_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p1.stdout)["rust_crate"]["verdict"] == "PASS"

    lib1 = ctypes.CDLL(str(rms_so))
    fn1 = lib1.rms_f64_c
    fn1.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_double]

    rng = np.random.default_rng(4801)
    Rows, D = 11, 53
    eps = 1e-6
    X = rng.uniform(-3.0, 3.0, size=(Rows, D)).astype(np.float64)
    X[0, :] = 0.0
    Gamma = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float64)
    Y = np.zeros((Rows, D), dtype=np.float64)
    fn1(X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Gamma.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Rows, D, eps)

    expected_rms = (X / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)) * Gamma
    np.testing.assert_allclose(Y, expected_rms, rtol=1e-11, atol=1e-11)

    ln_so = tmp_path / "layernorm_bf16.so"
    p2 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-norm", "--kind", "layernorm", "--dtype", "bf16", "--eps", "1e-5", "--func", "ln_bf16_c", "-o", str(ln_so)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p2.stdout)["verdict"] == "PASS"

    lib2 = ctypes.CDLL(str(ln_so))
    fn2 = lib2.ln_bf16_c
    fn2.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]

    D2 = 39
    eps2 = np.float32(1e-5)
    X2_bf16 = float32_to_bf16_u16(rng.uniform(-2.0, 2.0, size=(Rows, D2)).astype(np.float32))
    G2_bf16 = float32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(D2,)).astype(np.float32))
    B2_bf16 = float32_to_bf16_u16(rng.uniform(-0.5, 0.5, size=(D2,)).astype(np.float32))
    Y2_bf16 = np.zeros((Rows, D2), dtype=np.uint16)
    fn2(
        X2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        G2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        B2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        Y2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        Rows, D2, float(eps2),
    )

    Xf = bf16_u16_to_float32(X2_bf16)
    Gf = bf16_u16_to_float32(G2_bf16)
    Bf = bf16_u16_to_float32(B2_bf16)
    mu = np.mean(Xf, axis=-1, keepdims=True)
    var = np.mean((Xf - mu) ** 2, axis=-1, keepdims=True)
    expected_ln = ((Xf - mu) / np.sqrt(var + eps2)) * Gf + Bf
    np.testing.assert_allclose(bf16_u16_to_float32(Y2_bf16), expected_ln, rtol=2e-2, atol=2e-2)

    if shutil.which("cargo"):
        lib_rs = rms_crate / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_rmsnorm() {\n"
            + "        let x = vec![0.0f64; 4 * 8];\n"
            + "        let g = vec![1.0f64; 8];\n"
            + "        let mut y = vec![99.0f64; 4 * 8];\n"
            + "        invoke_verified(&x, &g, &mut y, 4, 8, 1e-6).unwrap();\n"
            + "        assert_eq!(y[0], 0.0);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(rms_crate), check=True, capture_output=True, text=True)
