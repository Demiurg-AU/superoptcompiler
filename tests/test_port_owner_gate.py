"""PORT-02a negative controls for the owner gate (external audit AUD-001..012).

The gate may only say PASS for a fully valid report; every deliberately broken report
below must NOT produce OWNER_ACCEPTANCE=PASS."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.portability.owner_gate import INFORMATIONAL, REQUIRED, JunitError, evaluate, statuses

ROOT = Path(__file__).resolve().parents[1]
IDS = ["tests.test_a::t1", "tests.test_a::t2"]


def good():
    return {
        "committed_checksums": {"PORT-00": True, "PORT-01": True},
        "legacy_vs_new": {"legacy_require_cpu": "PASS", "new_evaluator": {"eligible": True}},
        "execution_witness": {"zmm_refs": 8, "rc": 0, "result_ok": True, "binary_sha256": "ab" * 32},
        "production_kernels": {"registered": 71, "pass": 71, "still_held": 0, "missing": 0, "other": {}},
        "engine_build": {"shared_target": False, "base_rc": 0, "base_binary_sha256": "cd" * 32},
        "pytest_branch": {"rc": 1, "junit_ok": True, "n_tests": 500},
        "pytest_base": {"rc": 1, "junit_ok": True, "n_tests": 498},
        "delta": {"existing_transitions": [], "new_tests": {i: "PASS" for i in IDS}},
    }


def acc(rep):
    return evaluate(rep, IDS)["OWNER_ACCEPTANCE"]["status"]


def test_valid_report_passes():
    assert acc(good()) == "PASS"


def _mut(path, value):
    r = copy.deepcopy(good())
    cur = r
    for k in path[:-1]:
        cur = cur[k]
    if value is KeyError:
        del cur[path[-1]]
    else:
        cur[path[-1]] = value
    return r


@pytest.mark.parametrize("name,path,value,gate", [
    ("both_refuse_AUD001", ("legacy_vs_new",), {"legacy_require_cpu": "CPU_X", "new_evaluator": {"eligible": False}}, "NATIVE_ELIGIBILITY"),
    ("disagree", ("legacy_vs_new", "new_evaluator"), {"eligible": False}, "DISPATCH_AGREEMENT"),
    ("checksum_broken", ("committed_checksums", "PORT-01"), False, "EVIDENCE_INTEGRITY"),
    ("no_checksums", ("committed_checksums",), {}, "EVIDENCE_INTEGRITY"),
    ("sigill_AUD004", ("execution_witness", "rc"), -4, "ISA_EXECUTION"),
    ("scalar_fallback_no_zmm", ("execution_witness", "zmm_refs"), 0, "ISA_EXECUTION"),
    ("wrong_result", ("execution_witness", "result_ok"), False, "ISA_EXECUTION"),
    ("no_execution", ("execution_witness",), KeyError, "ISA_EXECUTION"),
    ("pytest_interrupted_AUD006", ("pytest_branch", "rc"), 2, "PYTEST_RUNS"),
    ("pytest_internal", ("pytest_base", "rc"), 3, "PYTEST_RUNS"),
    ("pytest_no_tests", ("pytest_base", "rc"), 5, "PYTEST_RUNS"),
    ("junit_broken", ("pytest_branch", "junit_ok"), False, "PYTEST_RUNS"),
    ("regression", ("delta", "existing_transitions"), [{"test": "x", "from": "PASS", "to": "FAIL"}], "REGRESSION"),
    ("missing_new_test_AUD003", ("delta", "new_tests"), {IDS[0]: "PASS"}, "PREREGISTRATION"),
    ("extra_new_test", ("delta", "new_tests"), {**{i: "PASS" for i in IDS}, "tests.test_z::t": "PASS"}, "PREREGISTRATION"),
    ("new_test_skipped", ("delta", "new_tests"), {IDS[0]: "PASS", IDS[1]: "SKIP"}, "PREREGISTRATION"),
    ("no_delta", ("delta",), "NOT_TESTED", "REGRESSION"),
    ("kernels_still_held", ("production_kernels", "still_held"), 71, "KERNEL_EXECUTION"),
    ("kernels_none_pass", ("production_kernels", "pass"), 0, "KERNEL_EXECUTION"),
    ("kernel_numeric_fail", ("production_kernels", "pass"), 70, "NUMERICAL_CORRECTNESS"),
    ("no_kernel_witness", ("production_kernels",), KeyError, "KERNEL_EXECUTION"),
    ("shared_rust_target_AUD005", ("engine_build", "shared_target"), True, "BUILD_INDEPENDENCE"),
    ("base_build_failed", ("engine_build", "base_rc"), 101, "BUILD_INDEPENDENCE"),
    ("no_build_record", ("engine_build",), KeyError, "BUILD_INDEPENDENCE"),
])
def test_negative_control_never_passes(name, path, value, gate):
    r = _mut(path, value)
    g = evaluate(r, IDS)
    assert g[gate]["status"] != "PASS", name
    assert g["OWNER_ACCEPTANCE"]["status"] != "PASS", name


def test_empty_frozen_list_never_passes():
    assert evaluate(good(), [])["OWNER_ACCEPTANCE"]["status"] != "PASS"


def test_duplicate_junit_ids_rejected_AUD008(tmp_path):
    x = tmp_path / "j.xml"
    x.write_text('<testsuite><testcase classname="a" name="t"/><testcase classname="a" name="t"/></testsuite>')
    with pytest.raises(JunitError):
        statuses(x)


def test_out_name_confined_AUD011():
    for bad in ("../x", "/tmp/x", "a/b", ".."):
        p = subprocess.run([sys.executable, "scripts/portability/owner_native_check.py",
                            "--env-label", "t", "--out-name", bad], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 2 and "plain directory name" in p.stderr, bad


def test_frozen_id_list_matches_registered_files():
    frozen = json.loads((ROOT / "evidence/portability/OWNER-CHECK/expected-new-test-ids.json").read_text())
    files = set()
    for st in ("PORT-00", "PORT-02", "PORT-02a", "PORT-02b", "PORT-02c"):
        files |= set(json.loads((ROOT / f"evidence/portability/{st}/expected-transitions.json").read_text())
                     ["expected_new_tests"]["files"])
    mods = {"tests/" + i.split("::")[0].split(".")[-1] + ".py" for i in frozen["ids"]}
    assert mods == files


def test_required_set_is_explicit_and_complete():
    """One source of truth for the number of acceptance conditions (review of the 6-vs-7 slip)."""
    g = evaluate(good(), IDS)
    assert len(REQUIRED) == 10 and len(set(REQUIRED)) == 10
    assert set(g) == set(REQUIRED) | set(INFORMATIONAL) | {"OWNER_ACCEPTANCE"}
    assert g["OWNER_ACCEPTANCE"]["required"] == list(REQUIRED)
    assert all(g[k]["status"] == "NOT_APPLICABLE" and g[k]["required"] is False for k in INFORMATIONAL)


def test_production_kernel_list_is_the_frozen_baseline():
    sys.path.insert(0, str(ROOT))
    from scripts.portability.owner_native_check import production_kernel_ids
    ids = production_kernel_ids()
    assert len(ids) == 71 and all("::" in i for i in ids)


def test_junit_messages_expose_cpu_hold(tmp_path):
    x = tmp_path / "j.xml"
    x.write_text('<testsuite><testcase classname="a" name="k"><failure message="RuntimeError: '
                 'CPU_COMPATIBILITY_HOLD:model">tb</failure></testcase></testsuite>')
    msgs = {}
    assert statuses(x, msgs) == {"a::k": "FAIL"} and "CPU_COMPATIBILITY_HOLD" in msgs["a::k"]


ALLOWED = ["tests.test_v02::t_z3"]


@pytest.mark.parametrize("trans,ok", [
    ([], True),
    ([{"test": "tests.test_v02::t_z3", "from": "FAIL", "to": "PASS"}], True),           # registered, env-dependent
    ([{"test": "tests.test_other::t", "from": "FAIL", "to": "PASS"}], False),           # unregistered improvement
    ([{"test": "tests.test_v02::t_z3", "from": "PASS", "to": "FAIL"}], False),          # registered id, wrong direction
    ([{"test": "tests.test_v02::t_z3", "from": "FAIL", "to": "SKIP"}], False),
    ([{"test": "tests.test_x::t", "from": "PASS", "to": "MISSING"}], False),            # lost test
])
def test_regression_allows_only_registered_fail_to_pass(trans, ok):
    r = good()
    r["delta"]["existing_transitions"] = trans
    st = evaluate(r, IDS, ALLOWED)["REGRESSION"]["status"]
    assert (st == "PASS") == ok
