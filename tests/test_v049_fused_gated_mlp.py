import ctypes
import json
import math
import shutil
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from frontend.fused_mlp_avx512 import prove_gated_mlp_stability

def test_z3_gated_mlp_proofs():
    p_sw = prove_gated_mlp_stability("swiglu", "f64")
    assert p_sw["verdict"] == "PASS" and p_sw["activation_bounded"] is True
    p_ge = prove_gated_mlp_stability("geglu", "bf16")
    assert p_ge["verdict"] == "PASS" and p_ge["bf16_to_f32_exact_embedding"] is True

def test_cli_fused_swiglu_f64_and_geglu_bf16_with_rust_ffi(tmp_path):
    sw_so = tmp_path / "swiglu_f64.so"
    sw_crate = tmp_path / "rust_swiglu"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-mlp", "--act", "swiglu", "--dtype", "f64", "--func", "swiglu_f64_c", "-o", str(sw_so), "--rust-crate-dir", str(sw_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p1.stdout)["rust_crate"]["verdict"] == "PASS"

    lib1 = ctypes.CDLL(str(sw_so))
    fn1 = lib1.swiglu_f64_c
    fn1.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_int, ctypes.c_int]

    rng = np.random.default_rng(4901)
    Rows, D = 9, 45
    G = rng.uniform(-6.0, 6.0, size=(Rows, D)).astype(np.float64)
    U = rng.uniform(-2.0, 2.0, size=(Rows, D)).astype(np.float64)
    Y = np.zeros((Rows, D), dtype=np.float64)
    fn1(G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Rows, D)

    expected_sw = (G / (1.0 + np.exp(-G))) * U
    np.testing.assert_allclose(Y, expected_sw, rtol=1e-11, atol=1e-11)

    ge_so = tmp_path / "geglu_bf16.so"
    p2 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-mlp", "--act", "geglu", "--dtype", "bf16", "--func", "geglu_bf16_c", "-o", str(ge_so)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p2.stdout)["verdict"] == "PASS"

    lib2 = ctypes.CDLL(str(ge_so))
    fn2 = lib2.geglu_bf16_c
    fn2.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 3 + [ctypes.c_int, ctypes.c_int]

    D2 = 37
    G2_bf16 = float32_to_bf16_u16(rng.uniform(-3.0, 3.0, size=(Rows, D2)).astype(np.float32))
    U2_bf16 = float32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(Rows, D2)).astype(np.float32))
    Y2_bf16 = np.zeros((Rows, D2), dtype=np.uint16)
    fn2(G2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), U2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), Y2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), Rows, D2)

    Gf = bf16_u16_to_float32(G2_bf16)
    Uf = bf16_u16_to_float32(U2_bf16)
    c1 = np.float32(math.sqrt(2.0 / math.pi))
    c2 = np.float32(0.044715)
    expected_ge = (np.float32(0.5) * Gf * (np.float32(1.0) + np.tanh(c1 * (Gf + c2 * (Gf ** 3))))) * Uf
    np.testing.assert_allclose(bf16_u16_to_float32(Y2_bf16), expected_ge, rtol=2e-2, atol=2e-2)

    if shutil.which("cargo"):
        lib_rs = sw_crate / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_swiglu() {\n"
            + "        let g = vec![0.0f64; 4 * 8];\n"
            + "        let u = vec![4.0f64; 4 * 8];\n"
            + "        let mut y = vec![99.0f64; 4 * 8];\n"
            + "        invoke_verified(&g, &u, &mut y, 4, 8).unwrap();\n"
            + "        assert_eq!(y[0], 0.0);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(sw_crate), check=True, capture_output=True, text=True)
