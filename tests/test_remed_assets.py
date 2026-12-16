"""AUD-P3-11: release components prepared reproducibly before the manifest is measured; every consumer checks them.

Live checks need the prepared components (scripts/portability/prepare_assets.py). Absence is a FAILURE, not a skip:
on a machine without them these tests report exactly what is missing."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
import prepare_assets as pa  # noqa: E402

from runtime import build_info as B  # noqa: E402


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------- placement rules (no overwrite, atomic) ----------------

def test_place_creates_atomically_reproduces_identical_and_refuses_different(tmp_path, monkeypatch):
    dest = tmp_path / "assets" / "x.bin"
    monkeypatch.setitem(pa.DEST, "baseline", dest)
    a = tmp_path / "a"
    a.write_bytes(b"one")
    r = pa.place("baseline", a, 0o644)
    assert r["status"] == "CREATED" and dest.read_bytes() == b"one" and not list(dest.parent.glob("*.partial"))
    assert pa.place("baseline", a, 0o644)["status"] == "REPRODUCED"
    b = tmp_path / "b"
    b.write_bytes(b"two")
    with pytest.raises(RuntimeError, match="ASSET_EXISTS_DIFFERENT:baseline"):
        pa.place("baseline", b, 0o644)
    assert dest.read_bytes() == b"one"                                   # never overwritten


# ---------------- Alive2 smoke judged by the summary, not by the exit code ----------------

def _fake_alive(tmp_path, wrong_reports_incorrect: bool):
    f = tmp_path / ("alive-tv-" + str(wrong_reports_incorrect))
    inc, cor = (1, 0) if wrong_reports_incorrect else (0, 1)
    f.write_text("#!/bin/sh\n"
                 f'if grep -q "shl i32 %x, 2" "$2"; then INC={inc}; COR={cor}; else INC=0; COR=1; fi\n'
                 'printf "Summary:\\n  %s correct transformations\\n  %s incorrect transformations\\n'
                 '  0 failed-to-prove transformations\\n  0 Alive2 errors\\n" $COR $INC\nexit 0\n')
    f.chmod(0o755)
    return f


def test_negative_control_alive_that_never_reports_a_mismatch_is_refused(tmp_path):
    s = pa.alive_smoke(_fake_alive(tmp_path, wrong_reports_incorrect=False), tmp_path / "s")
    assert s["correct_pair"] == "PASS" and s["wrong_pair_detected"] != "PASS"
    s = pa.alive_smoke(_fake_alive(tmp_path, wrong_reports_incorrect=True), tmp_path / "s2")
    assert s["wrong_pair_detected"] == "PASS" and s["wrong_pair_exit_code"] == 0      # exit 0 with a mismatch


def test_prepared_alive_tv_detects_a_wrong_transformation():
    exe = pa.DEST["alive-tv"]
    assert exe.is_file(), "toolchain/alive-tv missing: run scripts/portability/prepare_assets.py (not a skip)"
    s = pa.alive_smoke(exe, Path(os.environ.get("TMPDIR", "/tmp")) / f"alive-smoke-{os.getpid()}")
    assert s == {"correct_pair": "PASS", "wrong_pair_detected": "PASS", "wrong_pair_exit_code": 0}, s


# ---------------- consumers: verify_assets and dispatch fail closed ----------------

def _tree(tmp_path):
    root = tmp_path / "inst"
    files = {rel: (root / rel) for rel in ("toolchain/alive-tv", "engine/egraph/target/release/superopt-egraph",
                                           "runtime/assets/dispatch-policy.json", "runtime/assets/llvm_baseline/kernel.so")}
    for rel, p in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rel.encode())
    m = json.loads((ROOT / f"DISTRIBUTION-{B.VERSION}.json").read_text())
    m.update({"alive2_sha256": _sha(files["toolchain/alive-tv"]),
              "egraph_sha256": _sha(files["engine/egraph/target/release/superopt-egraph"]),
              "dispatch_policy_sha256": _sha(files["runtime/assets/dispatch-policy.json"]),
              "baseline_sha256": _sha(files["runtime/assets/llvm_baseline/kernel.so"])})
    (root / f"DISTRIBUTION-{B.VERSION}.json").write_text(json.dumps(m))
    return root, files


def test_verify_assets_passes_only_for_the_measured_components(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)
    root, files = _tree(tmp_path)
    B.verify_assets(root)
    files["runtime/assets/llvm_baseline/kernel.so"].write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="ASSET_INTEGRITY_FAILURE:runtime/assets/llvm_baseline/kernel.so"):
        B.verify_assets(root)


def test_missing_component_is_not_replaced_by_anything(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)
    root, files = _tree(tmp_path)
    files["runtime/assets/dispatch-policy.json"].unlink()
    with pytest.raises(OSError):
        B.verify_assets(root)


def test_manifest_with_null_asset_digest_cannot_verify(tmp_path, monkeypatch):
    # the owner's machine manifest had dispatch_policy_sha256 = null: no file can match it
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)
    root, files = _tree(tmp_path)
    m = json.loads((root / f"DISTRIBUTION-{B.VERSION}.json").read_text())
    m["dispatch_policy_sha256"] = None
    (root / f"DISTRIBUTION-{B.VERSION}.json").write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="ASSET_INTEGRITY_FAILURE:runtime/assets/dispatch-policy.json"):
        B.verify_assets(root)


def test_prepared_components_match_the_policy_binding():
    pol, base = pa.DEST["policy"], pa.DEST["baseline"]
    assert pol.is_file() and base.is_file(), "runtime/assets missing: run scripts/portability/prepare_assets.py (not a skip)"
    p = json.loads(pol.read_text())
    assert p == {"scope": "polynomial_i32_v013", "default_backend": "llvm_baseline", "default_binary_sha256": _sha(base),
                 "entries": [], "performance_claim": "NOT_MEASURED_FOR_NEW_BUILD"}


def test_preparation_evidence_reproduced_byte_identically():
    ev = json.loads((ROOT / "evidence/portability/REMED/AUD-P3-11/preparation-runs.json").read_text())
    first, second = ev["first"], ev["second"]
    assert first["verdict"] == second["verdict"] == "ASSETS_READY"
    assert {k: v["status"] for k, v in first["created"].items()} == {k: "CREATED" for k in first["created"]}
    assert second["statuses"] == {"alive-tv": "REPRODUCED", "egraph": "REPRODUCED", "baseline": "REPRODUCED", "policy": "REPRODUCED"}
    assert first["assets"] == second["assets"]
