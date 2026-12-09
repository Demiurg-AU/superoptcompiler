import ctypes
import math
import numpy as np
from frontend.fused_attention_avx512 import MemRef2D, build_verified_fused_attention_avx512, descriptor2d, prove_safe_softmax_stability

def _ref_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, scale: float) -> np.ndarray:
    scores = (Q @ K.T) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    return probs @ V

def test_z3_safe_softmax_proof():
    p = prove_safe_softmax_stability()
    assert p["verdict"] == "PASS"
    assert p["safe_softmax_overflow_free"] is True
    assert p["denominator_lower_bound_ge_1"] is True

def test_fused_self_attention_avx512_execution_and_tails(tmp_path):
    proof, so = build_verified_fused_attention_avx512(tmp_path, max_seq_len=512)
    assert proof["verdict"] == "PASS"

    lib = ctypes.CDLL(str(so))
    fn = lib._mlir_ciface_fused_self_attention_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 4 + [ctypes.c_double]

    S, D = 97, 69
    scale = 1.0 / math.sqrt(D)
    rng = np.random.default_rng(4301)
    Q = rng.uniform(-15.0, 15.0, size=(S, D)).astype(np.float64)
    K = rng.uniform(-15.0, 15.0, size=(S, D)).astype(np.float64)
    V = rng.uniform(-2.0, 2.0, size=(S, D)).astype(np.float64)
    O = np.zeros((S, D), dtype=np.float64)

    mQ, mK, mV, mO = descriptor2d(Q), descriptor2d(K), descriptor2d(V), descriptor2d(O)
    fn(ctypes.byref(mQ), ctypes.byref(mK), ctypes.byref(mV), ctypes.byref(mO), scale)

    expected = _ref_attention(Q, K, V, scale)
    np.testing.assert_allclose(O, expected, rtol=1e-11, atol=1e-11)
