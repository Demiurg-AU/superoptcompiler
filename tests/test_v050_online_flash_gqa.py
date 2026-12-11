import ctypes
import json
import math
import shutil
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from frontend.online_flash_gqa_avx512 import prove_online_flash_gqa_invariants

def test_z3_online_flash_gqa_invariants():
    p = prove_online_flash_gqa_invariants("bf16", is_causal=True, tile_bc=16)
    assert p["verdict"] == "PASS"
    assert p["online_tile_merge_invariant"] is True
    assert p["gqa_head_mapping_safe"] is True
    assert p["causal_mask_non_empty_denom_ge_1"] is True
    assert p["unbounded_sequence_length"] is True

def test_cli_online_causal_gqa_flash_attention_f64_and_bf16(tmp_path):
    so64 = tmp_path / "fgqa_f64.so"
    crate64 = tmp_path / "rust_fgqa"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-flash-gqa", "--dtype", "f64", "--causal", "--tile-bc", "16", "--func", "fgqa_f64_c", "-o", str(so64), "--rust-crate-dir", str(crate64)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p1.stdout)["rust_crate"]["verdict"] == "PASS"

    lib1 = ctypes.CDLL(str(so64))
    fn1 = lib1.fgqa_f64_c
    fn1.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 5 + [ctypes.c_double]

    B, Hq, Hkv, S, D = 2, 6, 2, 45, 21
    scale = 1.0 / math.sqrt(D)
    rng = np.random.default_rng(5001)
    Q = rng.uniform(-6.0, 6.0, size=(B, Hq, S, D)).astype(np.float64)
    K = rng.uniform(-6.0, 6.0, size=(B, Hkv, S, D)).astype(np.float64)
    V = rng.uniform(-2.0, 2.0, size=(B, Hkv, S, D)).astype(np.float64)
    O = np.zeros((B, Hq, S, D), dtype=np.float64)

    fn1(
        Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        O.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B, Hq, Hkv, S, D, scale,
    )

    K_rep = np.repeat(K, Hq // Hkv, axis=1)
    V_rep = np.repeat(V, Hq // Hkv, axis=1)
    scores = np.matmul(Q, np.transpose(K_rep, (0, 1, 3, 2))) * scale
    causal_mask = np.triu(np.ones((S, S), dtype=bool), k=1)
    scores = np.where(causal_mask, -np.inf, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    expected = np.matmul(probs, V_rep)
    np.testing.assert_allclose(O, expected, rtol=1e-11, atol=1e-11)

    so16 = tmp_path / "fgqa_bf16.so"
    p2 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-flash-gqa", "--dtype", "bf16", "--causal", "--tile-bc", "16", "--func", "fgqa_bf16_c", "-o", str(so16)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p2.stdout)["verdict"] == "PASS"

    lib2 = ctypes.CDLL(str(so16))
    fn2 = lib2.fgqa_bf16_c
    fn2.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 4 + [ctypes.c_int] * 5 + [ctypes.c_float]

    B2, Hq2, Hkv2, S2, D2 = 1, 4, 2, 37, 35
    sc2 = float(1.0 / math.sqrt(D2))
    Q2_bf16 = float32_to_bf16_u16(rng.uniform(-4.0, 4.0, size=(B2, Hq2, S2, D2)).astype(np.float32))
    K2_bf16 = float32_to_bf16_u16(rng.uniform(-4.0, 4.0, size=(B2, Hkv2, S2, D2)).astype(np.float32))
    V2_bf16 = float32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(B2, Hkv2, S2, D2)).astype(np.float32))
    O2_bf16 = np.zeros((B2, Hq2, S2, D2), dtype=np.uint16)

    fn2(
        Q2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        K2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        V2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        O2_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        B2, Hq2, Hkv2, S2, D2, sc2,
    )

    Qf = bf16_u16_to_float32(Q2_bf16)
    Kf = np.repeat(bf16_u16_to_float32(K2_bf16), Hq2 // Hkv2, axis=1)
    Vf = np.repeat(bf16_u16_to_float32(V2_bf16), Hq2 // Hkv2, axis=1)
    sc_ref = np.matmul(Qf, np.transpose(Kf, (0, 1, 3, 2))) * sc2
    cm2 = np.triu(np.ones((S2, S2), dtype=bool), k=1)
    sc_ref = np.where(cm2, -np.inf, sc_ref)
    sc_ref = sc_ref - np.max(sc_ref, axis=-1, keepdims=True)
    pr2 = np.exp(sc_ref) / np.sum(np.exp(sc_ref), axis=-1, keepdims=True)
    exp2 = np.matmul(pr2, Vf)
    np.testing.assert_allclose(bf16_u16_to_float32(O2_bf16), exp2, rtol=2e-2, atol=2e-2)

    if shutil.which("cargo"):
        lib_rs = crate64 / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_flash_gqa() {\n"
            + "        let q = vec![1.0f64; 1 * 4 * 8 * 16];\n"
            + "        let k = vec![0.5f64; 1 * 2 * 8 * 16];\n"
            + "        let v = vec![3.0f64; 1 * 2 * 8 * 16];\n"
            + "        let mut o = vec![0.0f64; 1 * 4 * 8 * 16];\n"
            + "        invoke_verified(&q, &k, &v, &mut o, 1, 4, 2, 8, 16, 0.25).unwrap();\n"
            + "        assert!((o[0] - 3.0).abs() < 1e-12);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(crate64), check=True, capture_output=True, text=True)
