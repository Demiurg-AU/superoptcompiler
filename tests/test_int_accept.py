"""INT ACCEPT: OWNER-NATIVE-02 preparation - preregistered expected status per new test, evidence integrity."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.portability import owner_native_check as onc  # noqa: E402
from scripts.portability.owner_gate import evaluate  # noqa: E402

# C-13: this branch is checked against the v3 list (OWNER-NATIVE-03); v2 stays for 1823105 (unchanged)
# C-29: each frozen list is bound to its checkpoint. The list of THIS checkout is v4 (OWNER-NATIVE-04, Phase III);
# v3 is still checked, against the test ids of its own checkpoint fca57ee (collected in a temporary worktree).
FROZEN_V3 = ROOT / "evidence/portability/CLOUD/ACCEPT/expected-new-test-ids.v3.json"
CHECKPOINT_V3 = "fca57ee0bf8942d36c98fdc2ec590b87cbbc1203"
FROZEN_V4 = ROOT / "evidence/portability/CLOUD3/ACCEPT/expected-new-test-ids.v4.json"
CHECKPOINT_V4 = "d2fc6006c0057342b60c3f06e5a5ae20b612d559"      # OWNER-NATIVE-04 runs at this commit
FROZEN_V5 = ROOT / "evidence/portability/CLOUD3/ACCEPT-v5/expected-new-test-ids.v5.json"
CHECKPOINT_V5 = "01b59dbc11a93a0e2a672e3c320eab4a545d4bf4"     # C22-NR head of integration/cloud-completion-v3
# OWNER-NATIVE-04R (remediation/on04-incidents) runs against v6; v5 stays bound to its own checkpoint
FROZEN = ROOT / "evidence/portability/REMED/ACCEPT-v6/expected-new-test-ids.v6.json"
BASE_IDS = ROOT / "evidence/portability/INT-port02e/ACCEPT/test-ids-at-base-8e463b9.txt"


def _rep(new: dict) -> dict:
    return {"committed_checksums": {"x": True}, "pytest_branch": {"rc": 1, "junit_ok": True, "n_tests": 5},
            "pytest_base": {"rc": 1, "junit_ok": True, "n_tests": 3},
            "delta": {"existing_transitions": [], "new_tests": new}}


def test_expected_status_rules():
    ids = ["t.a::p", "t.b::f", "t.c::e"]
    exp = {"t.a::p": "PASS", "t.b::f": "FAIL:UNPROVEN_CLAIM", "t.c::e": "ENV_DEPENDENT"}
    ok = evaluate(_rep({"t.a::p": "PASS", "t.b::f": "FAIL", "t.c::e": "FAIL"}), ids, expected_new_status=exp)
    assert ok["PREREGISTRATION"]["status"] == "PASS"
    a_fails = evaluate(_rep({"t.a::p": "FAIL", "t.b::f": "FAIL", "t.c::e": "PASS"}), ids, expected_new_status=exp)
    assert a_fails["PREREGISTRATION"]["status"] == "FAIL" and a_fails["PREREGISTRATION"]["detail"]["not_as_registered"] == ["t.a::p"]
    unproven_passes = evaluate(_rep({"t.a::p": "PASS", "t.b::f": "PASS", "t.c::e": "PASS"}), ids, expected_new_status=exp)
    assert unproven_passes["PREREGISTRATION"]["status"] == "FAIL"     # an unregistered change, either way
    old_rule = evaluate(_rep({"t.a::p": "PASS", "t.b::f": "FAIL", "t.c::e": "PASS"}), ids)
    assert old_rule["PREREGISTRATION"]["status"] == "FAIL"           # without the map every new test must PASS


def _collected(cwd) -> set:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=cwd, capture_output=True, text=True).stdout
    here = set()
    for line in out.splitlines():
        if "::" in line:
            parts = line.strip().split("::")
            mod = parts[0][:-3].replace("/", ".")
            here.add((mod + "." + ".".join(parts[1:-1]) if len(parts) > 2 else mod) + "::" + parts[-1])
    return here


def _check_list(frozen_path, here):
    d = json.loads(frozen_path.read_text())
    assert d["count"] == len(d["ids"]) == len(set(d["ids"])) == len(d["expected"])
    assert set(d["expected"]) == set(d["ids"])
    assert all(v == "PASS" or v.startswith(("FAIL:", "ENV_DEPENDENT")) for v in d["expected"].values())
    base = {x.strip() for x in BASE_IDS.read_text().splitlines() if x.strip()}
    assert set(d["ids"]) <= here, ("frozen new id missing", sorted(set(d["ids"]) - here)[:5])
    renamed = len(d.get("renamed", []))
    assert len(here - set(d["ids"])) + renamed == len(base), ("a test was added or removed after freezing",
                                                              sorted(here - base - set(d["ids"]))[:5])


def _check_at_checkpoint(tmp_path, frozen, checkpoint, label):
    wt = tmp_path / f"wt-{label}"
    sha = subprocess.run(["git", "rev-parse", "--verify", checkpoint + "^{commit}"], cwd=ROOT,
                         capture_output=True, text=True)
    assert sha.returncode == 0, f"checkpoint {checkpoint[:7]} not in this clone (CI must fetch full history)"
    r = subprocess.run(["git", "worktree", "add", "--detach", str(wt), sha.stdout.strip()], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    try:
        assert (wt / frozen.relative_to(ROOT)).read_bytes() == frozen.read_bytes()   # list unchanged since
        _check_list(frozen, _collected(wt))
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT, capture_output=True)


def test_frozen_v3_list_is_consistent_with_its_checkpoint(tmp_path):
    """C-29: OWNER-NATIVE-03's list, unchanged, against the tests of its own checkpoint (not of this checkout)."""
    _check_at_checkpoint(tmp_path, FROZEN_V3, CHECKPOINT_V3, "v3")


def test_frozen_v4_list_is_consistent_with_its_checkpoint(tmp_path):
    """C22-NR: OWNER-NATIVE-04's list, unchanged, against the tests of its own checkpoint d2fc600."""
    _check_at_checkpoint(tmp_path, FROZEN_V4, CHECKPOINT_V4, "v4")


def test_frozen_v5_list_is_consistent_with_its_checkpoint(tmp_path):
    """ON-04 remediation: the C22-NR list, unchanged, against the tests of its own checkpoint 01b59db."""
    _check_at_checkpoint(tmp_path, FROZEN_V5, CHECKPOINT_V5, "v5")


def test_frozen_list_is_consistent_with_this_checkout():
    d = json.loads(FROZEN.read_text())
    assert d["count"] == len(d["ids"]) == len(set(d["ids"])) == len(d["expected"])
    assert set(d["expected"]) == set(d["ids"])
    assert all(v == "PASS" or v.startswith(("FAIL:", "ENV_DEPENDENT")) for v in d["expected"].values())
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    here = set()
    for line in out.splitlines():
        if "::" in line:
            parts = line.strip().split("::")
            mod = parts[0][:-3].replace("/", ".")
            here.add((mod + "." + ".".join(parts[1:-1]) if len(parts) > 2 else mod) + "::" + parts[-1])
    base = {x.strip() for x in BASE_IDS.read_text().splitlines() if x.strip()}
    # new ids must be exact (they are stable under pytest 9.1.1 and 9.2.0); two BASE ids of
    # tests/test_installer_cpu_v0182 render differently across pytest versions (F14-b), so the rest is counted
    assert set(d["ids"]) <= here, ("frozen new id missing", sorted(set(d["ids"]) - here)[:5])
    # C-13: v3 lists the two registered renames (F14-b) as new ids; their base ids are counted in `base`
    renamed = len(d.get("renamed", []))
    assert len(here - set(d["ids"])) + renamed == len(base), ("a test was added or removed after freezing",
                                                              sorted(here - base - set(d["ids"]))[:5])


def test_owner_check_uses_the_new_list_and_verifies_integration_evidence():
    # C-29: OWNER-NATIVE-03 keeps its default list (v3); OWNER-NATIVE-04 passes the v4 list explicitly
    assert onc.FROZEN == FROZEN_V3
    assert "--frozen evidence/portability/CLOUD3/ACCEPT/expected-new-test-ids.v4.json" in \
        (ROOT / "scripts/portability/owner_native_04.sh").read_text()
    r04 = (ROOT / "scripts/portability/owner_native_04r.sh").read_text()
    assert 'FROZEN_LIST="evidence/portability/REMED/ACCEPT-v6/expected-new-test-ids.v6.json"' in r04
    assert r04.count('--frozen "$FROZEN_LIST"') == 2          # the normal run and --resume
    res = onc.verify_committed()
    ints = {k: v for k, v in res.items() if k.startswith("INT-port02e/")}
    assert len(ints) == 7 and all(ints.values()), ints
    cloud = {k: v for k, v in res.items() if k.startswith("CLOUD/")}
    assert len(cloud) >= 14 and all(cloud.values()), cloud
