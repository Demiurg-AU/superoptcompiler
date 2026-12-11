import ctypes
import math
import subprocess
import sys
import numpy as np

def test_v100_full_verified_transformer_decoder_block(tmp_path):
    """End-to-end v1.0.0 verification of a complete Z3-verified LLM Decoder Layer:
    RMSNorm -> 4D RoPE -> Online Causal GQA Flash-Attention -> Residual -> RMSNorm -> SwiGLU MLP.
    """
    norm_so = tmp_path / "e2e_norm.so"
    rope_so = tmp_path / "e2e_rope.so"
    attn_so = tmp_path / "e2e_fgqa.so"
    mlp_so = tmp_path / "e2e_mlp.so"

    for cmd in [
        [sys.executable, "-m", "runtime.cli", "compile-norm", "--kind", "rmsnorm", "--dtype", "f64", "--eps", "1e-6", "--func", "e2e_rmsnorm", "-o", str(norm_so)],
        [sys.executable, "-m", "runtime.cli", "compile-rope", "--dtype", "f64", "--func", "e2e_rope", "-o", str(rope_so)],
        [sys.executable, "-m", "runtime.cli", "compile-flash-gqa", "--dtype", "f64", "--causal", "--tile-bc", "8", "--func", "e2e_fgqa", "-o", str(attn_so)],
        [sys.executable, "-m", "runtime.cli", "compile-mlp", "--act", "swiglu", "--dtype", "f64", "--func", "e2e_swiglu", "-o", str(mlp_so)],
    ]:
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    fn_norm = ctypes.CDLL(str(norm_so)).e2e_rmsnorm
    fn_norm.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_double]

    fn_rope = ctypes.CDLL(str(rope_so)).e2e_rope
    fn_rope.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 4

    fn_attn = ctypes.CDLL(str(attn_so)).e2e_fgqa
    fn_attn.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 5 + [ctypes.c_double]

    fn_mlp = ctypes.CDLL(str(mlp_so)).e2e_swiglu
    fn_mlp.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_int, ctypes.c_int]

    B, Hq, Hkv, S, D = 1, 4, 2, 19, 16
    H_dim = Hq * D
    D_ff = 36
    eps = 1e-6
    scale = 1.0 / math.sqrt(D)
    rng = np.random.default_rng(10000)

    X = rng.uniform(-1.5, 1.5, size=(B, S, H_dim)).astype(np.float64)
    gamma1 = rng.uniform(0.8, 1.2, size=(H_dim,)).astype(np.float64)
    gamma2 = rng.uniform(0.8, 1.2, size=(H_dim,)).astype(np.float64)
    Wq = rng.uniform(-0.3, 0.3, size=(H_dim, Hq * D)).astype(np.float64)
    Wk = rng.uniform(-0.3, 0.3, size=(H_dim, Hkv * D)).astype(np.float64)
    Wv = rng.uniform(-0.3, 0.3, size=(H_dim, Hkv * D)).astype(np.float64)
    Wo = rng.uniform(-0.3, 0.3, size=(Hq * D, H_dim)).astype(np.float64)
    W_gate = rng.uniform(-0.3, 0.3, size=(H_dim, D_ff)).astype(np.float64)
    W_up = rng.uniform(-0.3, 0.3, size=(H_dim, D_ff)).astype(np.float64)
    W_down = rng.uniform(-0.3, 0.3, size=(D_ff, H_dim)).astype(np.float64)

    angles = rng.uniform(-np.pi, np.pi, size=(S, D // 2)).astype(np.float64)
    Cos, Sin = np.cos(angles), np.sin(angles)

    # 1. Pre-Norm 1 (C-ABI verified kernel)
    X_flat = np.ascontiguousarray(X.reshape(B * S, H_dim))
    X_norm1 = np.zeros_like(X_flat)
    fn_norm(
        X_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        gamma1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        X_norm1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B * S, H_dim, eps,
    )

    # 2. Q, K, V projections + 4D RoPE on Q and K (C-ABI verified kernel)
    Q = np.ascontiguousarray((X_norm1 @ Wq).reshape(B, S, Hq, D).transpose(0, 2, 1, 3))
    K = np.ascontiguousarray((X_norm1 @ Wk).reshape(B, S, Hkv, D).transpose(0, 2, 1, 3))
    V = np.ascontiguousarray((X_norm1 @ Wv).reshape(B, S, Hkv, D).transpose(0, 2, 1, 3))
    Q_rot = np.zeros_like(Q)
    K_rot = np.zeros_like(K)
    fn_rope(Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Cos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Sin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), B, Hq, S, D)
    fn_rope(K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Cos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Sin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), K_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), B, Hkv, S, D)

    # 3. Online Causal GQA Flash-Attention (C-ABI verified kernel)
    Attn_out = np.zeros_like(Q_rot)
    fn_attn(
        Q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Attn_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B, Hq, Hkv, S, D, scale,
    )

    # 4. Residual 1 + Pre-Norm 2 (C-ABI verified kernel)
    H1 = X_flat + (Attn_out.transpose(0, 2, 1, 3).reshape(B * S, H_dim) @ Wo)
    H1_norm = np.zeros_like(H1)
    fn_norm(
        H1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        gamma2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        H1_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B * S, H_dim, eps,
    )

    # 5. Fused SwiGLU MLP (C-ABI verified kernel) + Residual 2
    Gate = np.ascontiguousarray(H1_norm @ W_gate)
    Up = np.ascontiguousarray(H1_norm @ W_up)
    Swi = np.zeros_like(Gate)
    fn_mlp(
        Gate.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Up.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Swi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B * S, D_ff,
    )
    Y_final = H1 + (Swi @ W_down)

    # Pure NumPy reference
    def ref_rms(z, g):
        return (z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + eps)) * g

    def ref_rope(z):
        out = np.empty_like(z)
        out[..., 0::2] = z[..., 0::2] * Cos - z[..., 1::2] * Sin
        out[..., 1::2] = z[..., 0::2] * Sin + z[..., 1::2] * Cos
        return out

    xn1 = ref_rms(X_flat, gamma1)
    qr = ref_rope((xn1 @ Wq).reshape(B, S, Hq, D).transpose(0, 2, 1, 3))
    kr = np.repeat(ref_rope((xn1 @ Wk).reshape(B, S, Hkv, D).transpose(0, 2, 1, 3)), Hq // Hkv, axis=1)
    vr = np.repeat((xn1 @ Wv).reshape(B, S, Hkv, D).transpose(0, 2, 1, 3), Hq // Hkv, axis=1)
    sc = np.matmul(qr, np.transpose(kr, (0, 1, 3, 2))) * scale
    sc = np.where(np.triu(np.ones((S, S), dtype=bool), k=1), -np.inf, sc)
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    ao = np.matmul(np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True), vr)
    h1_ref = X_flat + (ao.transpose(0, 2, 1, 3).reshape(B * S, H_dim) @ Wo)
    h1n_ref = ref_rms(h1_ref, gamma2)
    g_ref, u_ref = h1n_ref @ W_gate, h1n_ref @ W_up
    y_ref = h1_ref + (((g_ref / (1.0 + np.exp(-g_ref))) * u_ref) @ W_down)

    np.testing.assert_allclose(Y_final, y_ref, rtol=1e-10, atol=1e-10)
