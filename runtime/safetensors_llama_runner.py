"""v2.1.0: Zero-Dependency Safetensors Loader & Verified Llama-3 / Qwen-2.5 Autoregressive LLM Runner."""
import ctypes
import json
import math
import pathlib
import struct
import numpy as np

from frontend.bf16_avx512 import bf16_u16_to_float32
from frontend.certified_adaptive_sparse_attn import check_argmax_preservation_runtime
from runtime.pytorch_backend import VerifiedLlamaDecoderRuntime

_DTYPE_INFO = {
    "F64": (np.float64, 8),
    "F32": (np.float32, 4),
    "BF16": (np.uint16, 2),
}

def save_safetensors(path: str | pathlib.Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> pathlib.Path:
    """Serialize a dict of NumPy arrays into standard HuggingFace `.safetensors` binary format."""
    p = pathlib.Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float64:
            dt_tag = "F64"
        elif arr.dtype == np.float32:
            dt_tag = "F32"
        elif arr.dtype == np.uint16:
            dt_tag = "BF16"
        else:
            raise ValueError(f"UNSUPPORTED_SAFETENSORS_DTYPE: {arr.dtype}")
        raw = arr.tobytes()
        header[name] = {"dtype": dt_tag, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    return p

def load_safetensors(path: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Load tensors from a HuggingFace `.safetensors` file with strict bounds validation."""
    p = pathlib.Path(path).resolve()
    data = p.read_bytes()
    if len(data) < 8:
        raise ValueError("TRUNCATED_SAFETENSORS_HEADER")
    hdr_len = struct.unpack("<Q", data[:8])[0]
    if 8 + hdr_len > len(data):
        raise ValueError("INVALID_SAFETENSORS_HEADER_LEN")
    header = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    body = memoryview(data)[8 + hdr_len :]
    out: dict[str, np.ndarray] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        dt_tag = spec["dtype"]
        if dt_tag not in _DTYPE_INFO:
            raise ValueError(f"UNSUPPORTED_SAFETENSORS_TAG: {dt_tag}")
        np_dt, item_sz = _DTYPE_INFO[dt_tag]
        shape = tuple(int(d) for d in spec["shape"])
        start, end = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
        expected_bytes = math.prod(shape) * item_sz if shape else item_sz
        if start < 0 or end > len(body) or (end - start) != expected_bytes:
            raise ValueError(f"SAFETENSORS_OFFSET_BOUNDS_ERROR: {name}")
        arr = np.frombuffer(body[start:end], dtype=np_dt).reshape(shape).copy()
        if dt_tag == "BF16":
            arr = bf16_u16_to_float32(arr).astype(np.float64)
        else:
            arr = arr.astype(np.float64)
        out[name] = np.ascontiguousarray(arr)
    return out

class VerifiedSafetensorsLlamaRunner:
    """End-to-end verified autoregressive LLM inference engine for Llama-3 / Qwen-2.5 Safetensors models."""

    def __init__(self, safetensors_path: str | pathlib.Path, config: dict, cert_dir: str | pathlib.Path | None = None):
        self.weights = load_safetensors(safetensors_path)
        self.num_layers = int(config["num_hidden_layers"])
        self.num_q_heads = int(config["num_attention_heads"])
        self.num_kv_heads = int(config["num_key_value_heads"])
        self.hidden_size = int(config["hidden_size"])
        self.head_dim = self.hidden_size // self.num_q_heads
        self.rope_theta = float(config.get("rope_theta", 10000.0))
        self.eps = float(config.get("rms_norm_eps", 1e-6))
        self.runtime = VerifiedLlamaDecoderRuntime(cert_dir=cert_dir, eps=self.eps)

    def _rope_tables(self, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim))
        angles = np.outer(np.arange(seq_len, dtype=np.float64), inv_freq)
        return np.ascontiguousarray(np.cos(angles)), np.ascontiguousarray(np.sin(angles))

    def forward_logits(self, token_ids: list[int]) -> np.ndarray:
        """Run full multi-layer Transformer forward pass and return next-token logits [vocab_size]."""
        if not token_ids:
            raise ValueError("EMPTY_PROMPT_TOKENS")
        embed = self.weights["model.embed_tokens.weight"]
        h = np.ascontiguousarray(embed[np.array(token_ids, dtype=np.int64)][None, :, :])  # [1, S, D]
        seq_len = h.shape[1]
        cos, sin = self._rope_tables(seq_len)

        for layer_idx in range(self.num_layers):
            pfx = f"model.layers.{layer_idx}"
            layer_w = {
                "norm1_gamma": self.weights[f"{pfx}.input_layernorm.weight"],
                "wq": self.weights[f"{pfx}.self_attn.q_proj.weight"],
                "wk": self.weights[f"{pfx}.self_attn.k_proj.weight"],
                "wv": self.weights[f"{pfx}.self_attn.v_proj.weight"],
                "wo": self.weights[f"{pfx}.self_attn.o_proj.weight"],
                "cos": cos,
                "sin": sin,
                "norm2_gamma": self.weights[f"{pfx}.post_attention_layernorm.weight"],
                "w_gate": self.weights[f"{pfx}.mlp.gate_proj.weight"],
                "w_up": self.weights[f"{pfx}.mlp.up_proj.weight"],
                "w_down": self.weights[f"{pfx}.mlp.down_proj.weight"],
            }
            h = self.runtime.forward_transformer_block(h, layer_w, num_q_heads=self.num_q_heads, num_kv_heads=self.num_kv_heads)

        # Final RMSNorm + LM Head projection on last token
        last_h = np.ascontiguousarray(h[:, -1, :])  # [1, D]
        norm_out = np.zeros_like(last_h)
        fn_norm = self.runtime._fn_norm
        g_final = self.weights["model.norm.weight"]
        fn_norm(
            last_h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            g_final.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            norm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1, self.hidden_size, self.eps,
        )
        lm_head = self.weights["lm_head.weight"]  # [D, Vocab]
        return (norm_out @ lm_head)[0]

    def generate_verified(self, prompt_ids: list[int], max_new_tokens: int = 8) -> dict:
        """Autoregressively generate tokens with per-step CAE Argmax-Preservation certification."""
        tokens = list(prompt_ids)
        step_audits = []
        ulp_eps = float(self.runtime.certificates.get("ieee754_ulp_audit", {}).get("certified_max_abs_rounding_error", 1e-4))
        for _ in range(max_new_tokens):
            logits = self.forward_logits(tokens)
            next_tok = int(np.argmax(logits))
            gate = check_argmax_preservation_runtime(logits.tolist(), epsilon=ulp_eps)
            step_audits.append({
                "generated_token": next_tok,
                "logit_margin": gate["margin"],
                "argmax_certified": gate["can_use_approximate"],
            })
            tokens.append(next_tok)
        return {
            "prompt_ids": list(prompt_ids),
            "generated_ids": tokens[len(prompt_ids) :],
            "full_sequence": tokens,
            "step_audits": step_audits,
            "certificates": self.runtime.certificates,
        }
