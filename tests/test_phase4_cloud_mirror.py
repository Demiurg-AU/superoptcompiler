import json
import subprocess
import sys

from optimizer.self_learning import SelfLearningExperienceStore
from runtime.cloud_mirror import CloudMirrorClient


def test_content_addressed_artifact_put_fetch_and_tamper_detection(tmp_path):
    mirror_dir = tmp_path / "cloud_mirror"
    client = CloudMirrorClient(mirror_dir)

    fake_so = tmp_path / "kernel.so"
    fake_so.write_bytes(b"\x7fELF_TEST_AVX512_KERNEL_PAYLOAD")

    put_res = client.put_artifact(fake_so, kind="kernel")
    assert put_res["status"] == "SYNCED"
    digest = put_res["sha256"]

    # Fetch intact artifact
    restored = tmp_path / "restored" / "kernel.so"
    fetch_res = client.fetch_artifact(digest, restored, kind="kernel", suffix=".so")
    assert fetch_res["status"] == "HIT"
    assert restored.read_bytes() == fake_so.read_bytes()

    # Tamper with mirror file and verify SHA-256 rejection
    mirror_obj = mirror_dir / put_res["mirror_key"]
    mirror_obj.write_bytes(b"CORRUPTED_BYTES")
    bad_out = tmp_path / "bad" / "kernel.so"
    reject_res = client.fetch_artifact(digest, bad_out, kind="kernel", suffix=".so")
    assert reject_res["status"] == "REJECTED"
    assert reject_res["reason"] == "SHA256_MISMATCH"
    assert not bad_out.exists()


def test_bidirectional_experience_sync_rejects_unverified_records(tmp_path):
    local_store_path = tmp_path / "local" / "exp.jsonl"
    mirror_dir = tmp_path / "cloud_mirror"

    local_store = SelfLearningExperienceStore(local_store_path)
    rec1 = local_store.record({
        "task_key": "gemm_64x64x64",
        "generalized": False,
        "shape": list((64, 64, 64)),
        "tile": list((32, 32, 32)),
        "z3_verdict": "PASS",
        "median_ns": 12000,
        "mca_ipc": 2.4,
        "reward_score": 99999.0,
    })

    # Seed mirror with one valid Z3-verified record and one tampered/unverified record
    remote_tmp = tmp_path / "remote_tmp.jsonl"
    remote_store = SelfLearningExperienceStore(remote_tmp)
    rec2 = remote_store.record({
        "task_key": "gemm_128x128x128",
        "generalized": True,
        "shape": list((128, 128, 128)),
        "tile": list((64, 128, 64)),
        "z3_verdict": "PASS",
        "median_ns": 45000,
        "mca_ipc": 2.6,
        "reward_score": 28000.0,
    })
    tampered = {**rec2, "reward_score": 9999999.0}  # hash no longer matches payload
    unproven = {**rec2, "z3_verdict": "FAIL"}

    ledger_file = mirror_dir / "ledger" / "self_learning_experience.jsonl"
    ledger_file.parent.mkdir(parents=True, exist_ok=True)
    ledger_file.write_text(
        json.dumps(rec2) + "\n" + json.dumps(tampered) + "\n" + json.dumps(unproven) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "runtime.cli",
            "mirror-sync",
            "--store",
            str(local_store_path),
            "--mirror",
            str(mirror_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["status"] == "SYNCED"
    assert out["pulled_verified"] == 1
    assert out["total_verified_records"] == 2

    final_hashes = {e["entry_sha256"] for e in local_store.load_all()}
    assert final_hashes == {rec1["entry_sha256"], rec2["entry_sha256"]}


def test_failsafe_when_remote_unreachable(tmp_path):
    local_store_path = tmp_path / "local" / "exp.jsonl"
    store = SelfLearningExperienceStore(local_store_path)
    store.record({
        "task_key": "gemm_64x64x64",
        "z3_verdict": "PASS",
        "reward_score": 50000.0,
    })

    # Non-existent rclone remote triggers graceful LOCAL_ONLY_FALLBACK without crashing
    client = CloudMirrorClient("nonexistent_remote_xyz:superopt-bucket")
    res = client.sync_experience(local_store_path)
    assert res["status"] == "LOCAL_ONLY_FALLBACK"
    assert res["total_verified_records"] == 1
