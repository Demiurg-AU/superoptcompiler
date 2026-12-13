"""v2.5.0: SpinQuant/MXFP4 Outlier Crest-Factor Guard (KGC-005-R) & ONNX GetCapability Partitioner."""
import numpy as np

SUPPORTED_SUPEROPT_OPS = {"MatMul", "Gemm", "RMSNorm", "LayerNormalization", "RotaryEmbedding", "Attention", "Silu"}

def evaluate_mxfp4_outlier_crest_guard(x: np.ndarray, max_crest_threshold: float = 6.5) -> dict:
    """Runtime / static KGC-005-R guard: checks crest factor max(|x|) / RMS(x) before enabling 4-bit MXFP4."""
    arr = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr ** 2))) + 1e-12
    peak = float(np.max(np.abs(arr)))
    crest = peak / rms
    safe_for_mxfp4 = bool(crest <= max_crest_threshold)
    return {
        "verdict": "PASS",
        "crest_factor": crest,
        "threshold": float(max_crest_threshold),
        "safe_for_mxfp4_fastpath": safe_for_mxfp4,
        "selected_precision": "MXFP4_HADAMARD" if safe_for_mxfp4 else "FP16_SAFE_FALLBACK",
    }

class SuperOptExecutionProvider:
    """ONNX Runtime-compatible Execution Provider implementing greedy GetCapability() subgraph partitioning."""

    def __init__(self, supported_ops: set[str] | None = None):
        self.supported_ops = supported_ops or set(SUPPORTED_SUPEROPT_OPS)

    def get_capability(self, graph_nodes: list[dict[str, str]]) -> dict:
        """Partition an ONNX graph into contiguous SuperOpt-verified partitions and host CPU/GPU fallback partitions."""
        partitions: list[dict] = []
        current_nodes: list[str] = []
        current_ep: str | None = None

        for node in graph_nodes:
            nid = node["name"]
            op = node["op_type"]
            target_ep = "SuperOptVerifiedEP" if op in self.supported_ops else "HostFallbackEP"
            if current_ep is None:
                current_ep = target_ep
                current_nodes = [nid]
            elif target_ep == current_ep:
                current_nodes.append(nid)
            else:
                partitions.append({"partition_id": f"part_{len(partitions)}", "provider": current_ep, "nodes": current_nodes})
                current_ep = target_ep
                current_nodes = [nid]

        if current_nodes and current_ep is not None:
            partitions.append({"partition_id": f"part_{len(partitions)}", "provider": current_ep, "nodes": current_nodes})

        claimed = sum(len(p["nodes"]) for p in partitions if p["provider"] == "SuperOptVerifiedEP")
        return {
            "verdict": "PASS",
            "total_nodes": len(graph_nodes),
            "claimed_by_superopt": claimed,
            "fallback_nodes": len(graph_nodes) - claimed,
            "partitions": partitions,
        }
