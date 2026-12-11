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
    assert (tmp_path / "certs" / "model_graph.cert.json").exists()
    assert rt.certificates["ieee754_ulp_audit"]["verdict"] == "PASS"

    @superopt_compile(cert_dir=tmp_path / "dec_certs")
    def infer_block(inp):
        return rt.forward_transformer_block(inp, weights, num_q_heads=Hq, num_kv_heads=Hkv)

    out2 = infer_block(x)
    np.testing.assert_allclose(out2, out, rtol=1e-13, atol=1e-13)
    assert infer_block.certificates["flash_gqa_attention"]["verdict"] == "PASS"
    assert superopt_torch_backend(infer_block) is infer_block
