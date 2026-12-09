import ctypes
import json
import math
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import (
    MemRef2D,
    bf16_u16_to_float32,
    build_verified_bf16_gemm_f32_avx512,
    descriptor2d,
    float32_to_bf16_u16,
    prove_bf16_to_f32_exact_embedding,
)

def test_bf16_gemm_f32_avx512_proof_and_execution(tmp_path):
    p = prove_bf16_to_f32_exact_embedding()
    assert p["verdict"] == "PASS"
    assert p["bf16_to_f32_exact_embedding"] is True

    proof, so = build_verified_bf16_gemm_f32_avx512(tmp_path)
    assert proof["verdict"] == "PASS"

    lib = ctypes.CDLL(str(so))
    fn = lib._mlir_ciface_bf16_gemm_f32_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3 + [ctypes.c_float, ctypes.c_float]

    rng = np.random.default_rng(4501)
    M, N, K = 29, 37, 43
    A_f32 = rng.uniform(-2.0, 2.0, size=(M, K)).astype(np.float32)
    B_f32 = rng.uniform(-2.0, 2.0, size=(K, N)).astype(np.float32)
    A_bf16 = float32_to_bf16_u16(A_f32)
    B_bf16 = float32_to_bf16_u16(B_f32)
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float32)
    C_out = C0.copy()

    mA, mB, mC = descriptor2d(A_bf16), descriptor2d(B_bf16), descriptor2d(C_out)
    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), 1.5, -0.25)

    expected = 1.5 * (bf16_u16_to_float32(A_bf16) @ bf16_u16_to_float32(B_bf16)) - 0.25 * C0
    np.testing.assert_allclose(C_out, expected, rtol=1e-5, atol=1e-5)

def test_cli_compile_attention_batched_mha_native_abi(tmp_path):
    out_so = tmp_path / "mha_fused.so"
    proc = subprocess.run(
        [
            sys.executable, "-m", "runtime.cli", "compile-attention",
            "--func", "mha_fused_c_abi", "--max-seq-len", "256",
            "-o", str(out_so),
        ],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["z3_proof"]["batched_3d_heads"] is True
    assert res["z3_proof"]["safe_softmax_overflow_free"] is True
    assert "void mha_fused_c_abi(const double * restrict Q" in out_so.with_suffix(".h").read_text()

    lib = ctypes.CDLL(str(out_so))
    fn = lib.mha_fused_c_abi
    fn.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 3 + [ctypes.c_double]

    BH, S, D = 4, 35, 21
    scale = 1.0 / math.sqrt(D)
    rng = np.random.default_rng(4502)
    Q = rng.uniform(-8.0, 8.0, size=(BH, S, D)).astype(np.float64)
    K = rng.uniform(-8.0, 8.0, size=(BH, S, D)).astype(np.float64)
    V = rng.uniform(-2.0, 2.0, size=(BH, S, D)).astype(np.float64)
    O = np.zeros((BH, S, D), dtype=np.float64)

    fn(
        Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        O.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        BH, S, D, scale,
    )

    scores = np.matmul(Q, np.transpose(K, (0, 2, 1))) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    expected = np.matmul(probs, V)
    np.testing.assert_allclose(O, expected, rtol=1e-11, atol=1e-11)
