import numpy as np
from runtime.safetensors_llm_engine import VerifiedSafetensorsLLMEngine, save_safetensors

def test_v210_safetensors_llm_end_to_end_generation(tmp_path):
    rng = np.random.default_rng(2101)
    vocab_size, num_layers, Hq, Hkv, Hd, Inter = 32, 2, 4, 2, 16, 48
    D = Hq * Hd
    tensors = {
        "model.embed_tokens.weight": rng.uniform(-0.2, 0.2, size=(vocab_size, D)).astype(np.float32),
        "model.norm.weight": rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32),
        "lm_head.weight": rng.uniform(-0.2, 0.2, size=(D, vocab_size)).astype(np.float32),
    }
    for l in range(num_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)
        tensors[p + "self_attn.q_proj.weight"] = rng.uniform(-0.15, 0.15, size=(D, D)).astype(np.float32)
        tensors[p + "self_attn.k_proj.weight"] = rng.uniform(-0.15, 0.15, size=(D, Hkv * Hd)).astype(np.float32)
        tensors[p + "self_attn.v_proj.weight"] = rng.uniform(-0.15, 0.15, size=(D, Hkv * Hd)).astype(np.float32)
        tensors[p + "self_attn.o_proj.weight"] = rng.uniform(-0.15, 0.15, size=(D, D)).astype(np.float32)
        tensors[p + "post_attention_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)
        tensors[p + "mlp.gate_proj.weight"] = rng.uniform(-0.15, 0.15, size=(D, Inter)).astype(np.float32)
        tensors[p + "mlp.up_proj.weight"] = rng.uniform(-0.15, 0.15, size=(D, Inter)).astype(np.float32)
        tensors[p + "mlp.down_proj.weight"] = rng.uniform(-0.15, 0.15, size=(Inter, D)).astype(np.float32)

    st_path = save_safetensors(
        tmp_path / "mini_llm.safetensors",
        tensors,
        metadata={"num_layers": str(num_layers), "num_q_heads": str(Hq), "num_kv_heads": str(Hkv), "rms_norm_eps": "1e-6"},
    )
    engine = VerifiedSafetensorsLLMEngine(st_path, cert_dir=tmp_path / "certs")
    res = engine.generate(prompt_ids=[1, 5, 12], max_new_tokens=5, cae_epsilon=1e-4)

    assert len(res["new_tokens"]) == 5
    assert all(0 <= t < vocab_size for t in res["new_tokens"])
    assert res["kernel_certificates"]["flash_gqa_attention"]["verdict"] == "PASS"
    assert res["kernel_certificates"]["ieee754_ulp_audit"]["verdict"] == "PASS"
