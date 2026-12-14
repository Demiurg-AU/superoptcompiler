import numpy as np
from runtime.pytorch_backend import VerifiedLlamaDecoderRuntime, compile as superopt_compile, superopt_torch_backend

def test_v200_verified_llama_decoder_runtime_and_decorator(tmp_path):
    rt = VerifiedLlamaDecoderRuntime(cert_dir=tmp_path / "certs", eps=1e-6)
    rng = np.random.default_rng(2001)
    B, S, Hq, Hkv, Hd, Inter = 2, 12, 4, 2, 16, 48
    D = Hq * Hd

    x = rng.uniform(-1.0, 1.0, size=(B, S, D))
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, Hd, 2, dtype=np.float64) / Hd))
    angles = np.outer(np.arange(S, dtype=np.float64), inv_freq)
    weights = {
        "norm1_gamma": rng.uniform(0.7, 1.3, size=(D,)),
        "wq": rng.uniform(-0.2, 0.2, size=(D, D)),
        "wk": rng.uniform(-0.2, 0.2, size=(D, Hkv * Hd)),
        "wv": rng.uniform(-0.2, 0.2, size=(D, Hkv * Hd)),
        "wo": rng.uniform(-0.2, 0.2, size=(D, D)),
        "cos": np.cos(angles),
        "sin": np.sin(angles),
        "norm2_gamma": rng.uniform(0.7, 1.3, size=(D,)),
        "w_gate": rng.uniform(-0.2, 0.2, size=(D, Inter)),
        "w_up": rng.uniform(-0.2, 0.2, size=(D, Inter)),
        "w_down": rng.uniform(-0.2, 0.2, size=(Inter, D)),
    }

    out = rt.forward_transformer_block(x, weights, num_q_heads=Hq, num_kv_heads=Hkv)
    assert out.shape == (B, S, D)
    assert np.all(np.isfinite(out))
    # Independent pure-NumPy reference check (catches any silent numerical perturbation in pt_* kernels)
    def _ref_rmsnorm(v, g, eps=1e-6):
        return v * (1.0 / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps)) * g
    def _ref_rope(q_in, cos_t, sin_t):
        q_even, q_odd = q_in[..., 0::2], q_in[..., 1::2]
        out_r = np.empty_like(q_in)
        out_r[..., 0::2] = q_even * cos_t[None, :, None, :] - q_odd * sin_t[None, :, None, :]
        out_r[..., 1::2] = q_even * sin_t[None, :, None, :] + q_odd * cos_t[None, :, None, :]
        return out_r
    h1 = _ref_rmsnorm(x, weights["norm1_gamma"])
    q = _ref_rope((h1 @ weights["wq"]).reshape(B, S, Hq, Hd), weights["cos"], weights["sin"])
    k = _ref_rope((h1 @ weights["wk"]).reshape(B, S, Hkv, Hd), weights["cos"], weights["sin"])
    v = (h1 @ weights["wv"]).reshape(B, S, Hkv, Hd)
    rep = Hq // Hkv
    k_rep, v_rep = np.repeat(k, rep, axis=2), np.repeat(v, rep, axis=2)
    mask = np.triu(np.full((S, S), -1e9), k=1)
    scores = np.einsum("bshd,bthd->bhst", q, k_rep) / np.sqrt(Hd) + mask[None, None, :, :]
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    attn_out = np.einsum("bhst,bthd->bshd", probs, v_rep).reshape(B, S, D) @ weights["wo"]
    h2 = x + attn_out
    n2 = _ref_rmsnorm(h2, weights["norm2_gamma"])
    gate = n2 @ weights["w_gate"]
    silu_gate = gate / (1.0 + np.exp(-gate))
    ref_out = h2 + ((silu_gate * (n2 @ weights["w_up"])) @ weights["w_down"])
    np.testing.assert_allclose(out, ref_out, rtol=1e-5, atol=1e-5)
    assert (tmp_path / "certs" / "model_graph.cert.json").exists()
    assert rt.certificates["ieee754_ulp_audit"]["verdict"] == "PASS"

    @superopt_compile(cert_dir=tmp_path / "dec_certs")
    def infer_block(inp):
        return rt.forward_transformer_block(inp, weights, num_q_heads=Hq, num_kv_heads=Hkv)

    out2 = infer_block(x)
    np.testing.assert_allclose(out2, out, rtol=1e-13, atol=1e-13)
    assert infer_block.certificates["flash_gqa_attention"]["verdict"] == "PASS"
    assert superopt_torch_backend(infer_block) is infer_block
