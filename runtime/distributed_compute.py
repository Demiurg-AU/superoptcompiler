"""Phase 5: Zero-Trust Distributed Compute Pool (Cocoon-inspired) with Local Z3/SHA-256 Verification."""
import hashlib
import json
import pathlib

from runtime.paths import experience_store
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from optimizer.self_learning import (
    DEFAULT_TILE_CANDIDATES,
    SelfLearningExperienceStore,
    learn_best_gemm_tiling,
)
from runtime.cloud_mirror import verify_experience_entry


def verify_worker_payload(result: dict, expected_task_key: str) -> tuple[bool, str]:
    """Zero-trust local gatekeeper: verify Z3 verdict, SHA-256 integrity, task binding, and reward math."""
    if not isinstance(result, dict) or result.get("verdict") != "PASS":
        return False, "WORKER_VERDICT_NOT_PASS"
    policy = result.get("selected_policy")
    if not isinstance(policy, dict):
        return False, "MISSING_SELECTED_POLICY"
    if policy.get("task_key") != expected_task_key:
        return False, "TASK_KEY_MISMATCH"
    if not verify_experience_entry(policy):
        return False, "SHA256_OR_Z3_TAMPERED"
    med_ns = policy.get("median_ns", 0)
    ipc = policy.get("mca_ipc", 0.0)
    if not isinstance(med_ns, int) or med_ns <= 0:
        return False, "INVALID_TIMING_METRIC"
    expected_reward = round((1e9 / med_ns) * (1.0 + 0.1 * float(ipc)), 4)
    if abs(float(policy.get("reward_score", -1.0)) - expected_reward) > 1e-3:
        return False, "REWARD_FORMULA_MISMATCH"
    return True, "VERIFIED"


def _run_local_shard(task_spec: dict) -> dict:
    """Execute one isolated tile-search shard in a sandboxed temporary store."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="superopt-node-shard-") as td:
        tmp_store = pathlib.Path(td) / "shard_exp.jsonl"
        res = learn_best_gemm_tiling(
            M=int(task_spec["M"]),
            N=int(task_spec["N"]),
            K=int(task_spec["K"]),
            generalized=bool(task_spec.get("generalized", False)),
            store_path=tmp_store,
            candidates=[tuple(c) for c in task_spec["candidates"]],
        )
        res["node_id"] = task_spec.get("node_id", "local://sandbox-worker")
        return res


def _dispatch_to_node(node_url: str, task_spec: dict, timeout_s: int = 60) -> dict:
    """Dispatch shard either to local sandbox process or remote HTTP compute node."""
    spec = {**task_spec, "node_id": node_url}
    if node_url.startswith("local://"):
        return _run_local_shard(spec)
    req = urllib.request.Request(
        url=f"{node_url.rstrip('/')}/v1/compute/gemm-shard",
        data=json.dumps(spec).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        payload["node_id"] = node_url
        return payload


class DistributedComputeCoordinator:
    """Distributes tile-optimization shards across local/remote nodes and enforces zero-trust verification."""

    def __init__(self, nodes: list[str] | None = None, max_workers: int = 2):
        self.nodes = nodes or ["local://worker-0", "local://worker-1"]
        self.max_workers = max(1, min(max_workers, len(self.nodes)))

    def run_distributed_search(
        self,
        M: int = 128,
        N: int = 128,
        K: int = 128,
        generalized: bool = False,
        store_path: str | pathlib.Path | None = None,
        candidates: list[tuple[int, int, int]] | None = None,
    ) -> dict:
        store_path = experience_store(store_path)
        pool = list(candidates or DEFAULT_TILE_CANDIDATES)
        task_key = f"gemm_{'gen_' if generalized else ''}{M}x{N}x{K}"
        store = SelfLearningExperienceStore(store_path)

        # Partition candidate tiles across available nodes (round-robin shards)
        shards: list[tuple[str, dict]] = []
        n_nodes = len(self.nodes)
        for idx, node_url in enumerate(self.nodes):
            node_cands = [list(c) for i, c in enumerate(pool) if i % n_nodes == idx]
            if not node_cands:
                continue
            shards.append((
                node_url,
                {
                    "M": M,
                    "N": N,
                    "K": K,
                    "generalized": generalized,
                    "candidates": node_cands,
                },
            ))

        node_reports = []
        accepted_trials = []

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(_dispatch_to_node, node_url, spec): (node_url, spec)
                for node_url, spec in shards
            }
            for fut in as_completed(future_map):
                node_url, spec = future_map[fut]
                try:
                    raw_res = fut.result()
                    ok, reason = verify_worker_payload(raw_res, task_key)
                    if not ok:
                        # Zero-trust fallback: re-compute untrusted shard locally
                        fallback_res = _run_local_shard({**spec, "node_id": "local://fallback-verifier"})
                        ok_fb, _ = verify_worker_payload(fallback_res, task_key)
                        node_reports.append({
                            "node": node_url,
                            "status": "REJECTED_AND_RECOVERED_LOCALLY" if ok_fb else "REJECTED",
                            "reject_reason": reason,
                        })
                        if ok_fb:
                            for trial in fallback_res.get("all_trials", []):
                                if verify_experience_entry(trial):
                                    clean = {k: v for k, v in trial.items() if k != "entry_sha256"}
                                    accepted_trials.append(store.record(clean))
                        continue

                    for trial in raw_res.get("all_trials", []):
                        if verify_experience_entry(trial):
                            clean = {k: v for k, v in trial.items() if k != "entry_sha256"}
                            accepted_trials.append(store.record(clean))
                    node_reports.append({
                        "node": node_url,
                        "status": "VERIFIED_PASS",
                        "trials_accepted": len(raw_res.get("all_trials", [])),
                    })
                except Exception as exc:
                    # Fail-safe: unreachable remote node falls back to local sandbox execution
                    fallback_res = _run_local_shard({**spec, "node_id": "local://fallback-offline"})
                    for trial in fallback_res.get("all_trials", []):
                        if verify_experience_entry(trial):
                            clean = {k: v for k, v in trial.items() if k != "entry_sha256"}
                            accepted_trials.append(store.record(clean))
                    node_reports.append({
                        "node": node_url,
                        "status": "NODE_OFFLINE_FALLBACK_LOCAL",
                        "error": str(exc),
                    })

        winner = store.best_recipe(task_key)
        return {
            "verdict": "PASS" if winner else "ABSTAIN",
            "mode": "DISTRIBUTED_ZERO_TRUST",
            "task_key": task_key,
            "nodes_queried": len(shards),
            "node_reports": node_reports,
            "accepted_trials": len(accepted_trials),
            "selected_policy": winner,
        }


class _ComputeNodeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/compute/gemm-shard":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        res = _run_local_shard(body)
        encoded = json.dumps(res).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        return


def create_worker_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _ComputeNodeHandler)
