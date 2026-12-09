import ctypes
import json
import math
import shutil
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from frontend.fused_attention_avx512 import prove_bf16_safe_softmax_stability

def test_bf16_batched_mha_z3_proof_cli_and_rust_ffi(tmp_path):
    p = prove_bf16_safe_softmax_stability()
    assert p["verdict"] == "PASS"
    assert p["bf16_to_f32_exact_embedding"] is True
    assert p["safe_softmax_overflow_free"] is True

    out_so = tmp_path / "mha_bf16.so"
    crate_dir = tmp_path / "rust_mha_bf16"
    proc = subprocess.run(
        [
            sys.executable, "-m", "runtime.cli", "compile-attention",
            "--dtype", "bf16", "--func", "mha_bf16_c_abi", "--max-seq-len", "256",
            "-o", str(out_so), "--rust-crate-dir", str(crate_dir),
        ],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["rust_crate"]["verdict"] == "PASS"
    assert "void mha_bf16_c_abi(const uint16_t * restrict Q" in out_so.with_suffix(".h").read_text()

    lib = ctypes.CDLL(str(out_so))
    fn = lib.mha_bf16_c_abi
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 4 + [ctypes.c_int] * 3 + [ctypes.c_float]

    BH, S, D = 3, 41, 37
    scale = float(1.0 / math.sqrt(D))
    rng = np.random.default_rng(4701)
    Q_bf16 = float32_to_bf16_u16(rng.uniform(-4.0, 4.0, size=(BH, S, D)).astype(np.float32))
    K_bf16 = float32_to_bf16_u16(rng.uniform(-4.0, 4.0, size=(BH, S, D)).astype(np.float32))
    V_bf16 = float32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(BH, S, D)).astype(np.float32))
    O_bf16 = np.zeros((BH, S, D), dtype=np.uint16)

    fn(
        Q_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        K_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        V_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        O_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        BH, S, D, scale,
    )

    Qf = bf16_u16_to_float32(Q_bf16)
    Kf = bf16_u16_to_float32(K_bf16)
    Vf = bf16_u16_to_float32(V_bf16)
    scores = np.matmul(Qf, np.transpose(Kf, (0, 2, 1))) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    expected = np.matmul(probs, Vf)
    np.testing.assert_allclose(bf16_u16_to_float32(O_bf16), expected, rtol=2e-2, atol=2e-2)

    if shutil.which("cargo"):
        lib_rs = crate_dir / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_bf16_mha() {\n"
            + "        let one_bf16: u16 = 0x3F80;\n"
            + "        let q = vec![one_bf16; 2 * 4 * 16];\n"
            + "        let k = vec![one_bf16; 2 * 4 * 16];\n"
            + "        let v = vec![one_bf16; 2 * 4 * 16];\n"
            + "        let mut o = vec![0u16; 2 * 4 * 16];\n"
            + "        invoke_verified(&q, &k, &v, &mut o, 2, 4, 16, 0.25).unwrap();\n"
            + "        assert_eq!(o[0], one_bf16);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(crate_dir), check=True, capture_output=True, text=True)
