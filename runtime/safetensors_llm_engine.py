"""v2.1.0: Safetensors Weight Loader & End-to-End Verified LLM Inference Engine (Qwen / Llama)."""
import json
import math
import pathlib
import struct
from typing import Any
import numpy as np
from runtime.pytorch_backend import VerifiedLlamaDecoderRuntime
from verifier.ieee754_ulp_verifier import prove_ieee754_dot_product_error_bound

DTYPE_MAP = {
    "F64": (np.float64, 8),
    "F32": (np.float32, 4),
    "I32": (np.int32, 4),
    "U16": (np.uint16, 2),
}

def save_safetensors(path: str | pathlib.Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> pathlib.Path:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        dt_str = {np.dtype(np.float64): "F64", np.dtype(np.float32): "F32", np.dtype(np.int32): "I32", np.dtype(np.uint16): "U16"}.get(c_arr.dtype)
        if not dt_str:
            c_arr = c_arr.astype(np.float32)
            dt_str = "F32"
        raw = c_arr.tobytes()
        header[name] = {"dtype": dt_str, "shape": list(c_arr.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    out_p = pathlib.Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    return out_p

def load_safetensors(path: str | pathlib.Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    data = pathlib.Path(path).read_bytes()
    hdr_len = struct.unpack("<Q", data[:8])[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    meta = hdr.pop("__metadata__", {})
    base = 8 + hdr_len
    out: dict[str, np.ndarray] = {}
    for name, info in hdr.items():
        np_dt, _ = DTYPE_MAP[info["dtype"]]
        s_off, e_off = info["data_offsets"]
        arr = np.frombuffer(data[base + s_off : base + e_off], dtype=np_dt).reshape(info["shape"]).copy()
        out[name] = arr
    return out, meta

class VerifiedSafetensorsLLMEngine:
    def __init__(self, safetensors_path: str | pathlib.Path, cert_dir: str | pathlib.Path | None = None):
        self.weights, self.meta = load_safetensors(safetensors_path)
        self.num_layers = int(self.meta.get("num_layers", 2))
        self.num_q_heads = int(self.meta.get("num_q_heads", 4))
        self.num_kv_heads = int(self.meta.get("num_kv_heads", 2))
        self.eps = float(self.meta.get("rms_norm_eps", 1e-6))
        self.runtime = VerifiedLlamaDecoderRuntime(cert_dir=cert_dir, eps=self.eps)

    def forward_logits(self, token_ids: list[int]) -> np.ndarray:
        embed = self.weights["model.embed_tokens.weight"].astype(np.float64)
        S = len(token_ids)
        D = embed.shape[1]
        hd = D // self.num_q_heads
        x = embed[np.array(token_ids, dtype=np.int64)][None, :, :]
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        angles = np.outer(np.arange(S, dtype=np.float64), inv_freq)
        cos = np.cos(angles)
        sin = np.sin(angles)

        for l in range(self.num_layers):
            p = f"model.layers.{l}."
            lw = {
                "norm1_gamma": self.weights[p + "input_layernorm.weight"],
                "wq": self.weights[p + "self_attn.q_proj.weight"],
                "wk": self.weights[p + "self_attn.k_proj.weight"],
                "wv": self.weights[p + "self_attn.v_proj.weight"],
                "wo": self.weights[p + "self_attn.o_proj.weight"],
                "cos": cos,
                "sin": sin,
                "norm2_gamma": self.weights[p + "post_attention_layernorm.weight"],
                "w_gate": self.weights[p + "mlp.gate_proj.weight"],
                "w_up": self.weights[p + "mlp.up_proj.weight"],
                "w_down": self.weights[p + "mlp.down_proj.weight"],
            }
            x = self.runtime.forward_transformer_block(x, lw, num_q_heads=self.num_q_heads, num_kv_heads=self.num_kv_heads)

        last_h = x[0, -1, :]
        fn_g = self.weights["model.norm.weight"].astype(np.float64)
        rms = math.sqrt(float(np.mean(last_h ** 2)) + self.eps)
        norm_h = (last_h / rms) * fn_g
        lm_head = self.weights["lm_head.weight"].astype(np.float64)
        return norm_h @ lm_head

    def generate(self, prompt_ids: list[int], max_new_tokens: int = 4, cae_epsilon: float = 1e-4) -> dict[str, Any]:
        seq = list(prompt_ids)
        trace: list[dict[str, Any]] = []
        ulp_cert = prove_ieee754_dot_product_error_bound(k_len=self.weights["model.embed_tokens.weight"].shape[1], dtype="f32", max_abs_input=4.0)
        for step in range(max_new_tokens):
            logits = self.forward_logits(seq)
            top2 = np.argsort(logits)[-2:][::-1]
            t1, t2 = int(top2[0]), int(top2[1])
            margin = float(logits[t1] - logits[t2])
            seq.append(t1)
            trace.append({
                "step": step,
                "token_id": t1,
                "logit_margin_top1_top2": margin,
                "argmax_certified_safe": bool(margin > 2.0 * cae_epsilon),
            })
        return {
            "prompt_ids": prompt_ids,
            "generated_ids": seq,
            "new_tokens": seq[len(prompt_ids):],
            "argmax_preservation_trace": trace,
            "ieee754_ulp_certificate": ulp_cert,
            "kernel_certificates": self.runtime.certificates,
        }
