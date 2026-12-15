"""C-13 OWNER-NATIVE-03 preparation: v3 frozen list, v2 unchanged, registered renames in the gate, procedure."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.portability import owner_native_check as onc  # noqa: E402
from scripts.portability.owner_gate import evaluate  # noqa: E402

V2 = ROOT / "evidence/portability/INT-port02e/ACCEPT/expected-new-test-ids.v2.json"
V3 = ROOT / "evidence/portability/CLOUD/ACCEPT/expected-new-test-ids.v3.json"
SCRIPT = ROOT / "scripts/portability/owner_native_03.sh"


def test_v2_list_for_1823105_is_unchanged():
    assert hashlib.sha256(V2.read_bytes()).hexdigest() == "7c75da02ee1dc0007e1fc3b5aeb4d91c0d8f6500d384506812cf19e285e9011f"
    assert onc.FROZEN_V2 == V2


def test_owner_check_uses_v3_and_passes_renames():
    assert onc.FROZEN == V3
    d = json.loads(V3.read_text())
    assert d["base"] == "8e463b9" and d["count"] == len(d["ids"]) and len(d["renamed"]) == 2
    assert all(r["new_id"] in d["ids"] for r in d["renamed"])


def _rep(trans, new):
    return {"committed_checksums": {"x": True}, "pytest_branch": {"rc": 1, "junit_ok": True, "n_tests": 5},
            "pytest_base": {"rc": 1, "junit_ok": True, "n_tests": 3},
            "delta": {"existing_transitions": trans, "new_tests": new}}


REN = [{"base_prefix": "t.inst::case[long", "new_id": "t.inst::case[short]"}]


def test_registered_rename_with_same_status_is_not_a_regression():
    trans = [{"test": "t.inst::case[long text\\n]", "from": "PASS", "to": "MISSING"}]
    g = evaluate(_rep(trans, {"t.inst::case[short]": "PASS"}), ["t.inst::case[short]"], renamed=REN)
    assert g["REGRESSION"]["status"] == "PASS", g["REGRESSION"]


def test_rename_with_another_status_is_a_regression():
    trans = [{"test": "t.inst::case[long text\\n]", "from": "PASS", "to": "MISSING"}]
    g = evaluate(_rep(trans, {"t.inst::case[short]": "FAIL"}), ["t.inst::case[short]"], renamed=REN)
    assert g["REGRESSION"]["status"] == "FAIL"


def test_unregistered_lost_test_is_a_regression():
    trans = [{"test": "t.other::gone", "from": "PASS", "to": "MISSING"}]
    g = evaluate(_rep(trans, {"t.inst::case[short]": "PASS"}), ["t.inst::case[short]"], renamed=REN)
    assert g["REGRESSION"]["status"] == "FAIL"
    g0 = evaluate(_rep(trans, {"t.inst::case[short]": "PASS"}), ["t.inst::case[short]"])
    assert g0["REGRESSION"]["status"] == "FAIL"


def test_procedure_script_stops_on_wrong_sha_and_runs_characterizations_first():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    s = SCRIPT.read_text()
    assert "HEAD_MISMATCH" in s and "exit 95" in s
    assert s.index("run_wide") < s.index("owner_native_check.py") and s.index("run expf") < s.index("owner_native_check.py")
    assert "--out-name OWNER-NATIVE-03" in s and "OWNER_CHECK_EXIT" in s
