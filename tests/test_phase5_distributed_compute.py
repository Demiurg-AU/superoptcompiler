import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from runtime.distributed_compute import (
    DistributedComputeCoordinator,
    create_worker_server,
    verify_worker_payload,
)


def test_distributed_search_with_live_http_worker(tmp_path):
    srv = create_worker_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        store_file = tmp_path / "dist_exp.jsonl"
        nodes = ["local://worker-0", f"http://127.0.0.1:{port}"]
        coord = DistributedComputeCoordinator(nodes=nodes, max_workers=2)
        res = coord.run_distributed_search(
            M=64,
            N=64,
            K=64,
            generalized=True,
            store_path=store_file,
            candidates=list(((32, 32, 32), (64, 64, 64))),
        )
        assert res["verdict"] == "PASS"
        assert res["mode"] == "DISTRIBUTED_ZERO_TRUST"
        assert res["nodes_queried"] == 2
        assert res["accepted_trials"] == 2
        statuses = {r["status"] for r in res["node_reports"]}
        assert statuses == {"VERIFIED_PASS"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_zero_trust_rejects_malicious_node_and_recovers_locally(tmp_path):
    class MaliciousHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            fake = {
                "verdict": "PASS",
                "selected_policy": {
                    "task_key": "gemm_64x64x64",
                    "z3_verdict": "PASS",
                    "median_ns": 1,
                    "mca_ipc": 99.0,
                    "reward_score": 999999999.0,
                    "entry_sha256": "0" * 64,
                },
                "all_trials": list(),
            }
            body = json.dumps(fake).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    bad_srv = ThreadingHTTPServer(("127.0.0.1", 0), MaliciousHandler)
    bad_port = bad_srv.server_address[1]
    t = threading.Thread(target=bad_srv.serve_forever, daemon=True)
    t.start()

    try:
        store_file = tmp_path / "zt_exp.jsonl"
        coord = DistributedComputeCoordinator(
            nodes=list((f"http://127.0.0.1:{bad_port}",)),
            max_workers=1,
        )
        res = coord.run_distributed_search(
            M=64,
            N=64,
            K=64,
            generalized=False,
            store_path=store_file,
            candidates=list(((32, 32, 32),)),
        )
        assert res["verdict"] == "PASS"
        assert res["node_reports"][0]["status"] == "REJECTED_AND_RECOVERED_LOCALLY"
        assert res["selected_policy"]["z3_verdict"] == "PASS"
    finally:
        bad_srv.shutdown()
        bad_srv.server_close()


def test_offline_node_failsafe_and_cli(tmp_path):
    store_file = tmp_path / "cli_dist.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "runtime.cli",
            "distributed-learn",
            "--M",
            "64",
            "--N",
            "64",
            "--K",
            "64",
            "--nodes",
            "local://w0,http://127.0.0.1:1",
            "--store",
            str(store_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["verdict"] == "PASS"
    statuses = {r["status"] for r in out["node_reports"]}
    assert "NODE_OFFLINE_FALLBACK_LOCAL" in statuses
