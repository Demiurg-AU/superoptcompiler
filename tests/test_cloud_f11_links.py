"""C-05 F11: numeric assertions in helper modules of other files are recognised, and M=PASS requires a
failing numpy comparison LINKED (shared memory) to the perturbed / written buffer."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import harness  # noqa: E402

F = "tests/witness_fixtures/wf_f11_cases.py"
CASES = ["test_helper_equal", "test_helper_testing_assert", "test_unrelated_numeric", "test_copy_compare"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    assert shutil.which("gdb") and shutil.which("gcc"), "needs gdb, gcc"
    out = tmp_path_factory.mktemp("c05")
    rows = harness.run(ROOT, [f"{F}::{c}" for c in CASES], ("avx",), out, isa_levels=False)
    return rows, out


def _w(run, case):
    return run[0][f"{F}::{case}"]


@pytest.mark.parametrize("case", ["test_helper_equal", "test_helper_testing_assert"])
def test_assertion_in_other_file_is_causal(run, case):
    r = _w(run, case)
    assert r["witness"]["N"] == "PASS" and r["witness"]["M"] == "PASS", r
    assert set(r["perturbation"].values()) == {"causal"}


@pytest.mark.parametrize("case", ["test_unrelated_numeric", "test_copy_compare"])
def test_unlinked_numeric_failure_is_never_m_pass(run, case):
    r = _w(run, case)
    assert r["witness"]["N"] == "PASS" and r["written_roles"], r
    assert r["witness"]["M"] == "NOT_TESTED", r
    assert set(r["perturbation"].values()) == {"inconclusive"}


def test_helper_registry_recorded_with_hash(run):
    reg = json.loads((run[1] / "numeric-assertions-final.json").read_text())
    h = reg["tests/witness_fixtures/wf_f11_helpers.py"]
    assert h["lines"] and len(h["sha256"]) == 64


def test_evidence_has_no_absolute_paths(run):
    for p in run[1].glob("*.jsonl"):
        for line in p.read_text().splitlines():
            for c in json.loads(line).get("numeric_checks", []):
                assert not c["file"].startswith("/"), c


# ---- pure rule (no gdb) ----

def _ev(site, checks):
    return [{"event": "outcome", "when": "call", "outcome": "failed", "failure_site": site, "numeric_checks": checks}]


SITE = {"exc": "AssertionError", "file": None, "line": None,
        "repo_site": {"file": "tests/witness_fixtures/wf_f11_helpers.py", "line": 6}}


def test_rule_requires_linked_failed_check():
    reg = {}
    assert harness.causal_outcome(_ev(SITE, [{"linked": True, "failed": True}]), reg, F) == "causal"
    assert harness.causal_outcome(_ev(SITE, [{"linked": False, "failed": True}]), reg, F) == "inconclusive"
    assert harness.causal_outcome(_ev(SITE, [{"linked": True, "failed": False}]), reg, F) == "inconclusive"
    assert harness.causal_outcome(_ev(SITE, []), reg, F) == "inconclusive"


def test_rule_requires_registered_line_and_assertion():
    bad_line = dict(SITE, repo_site={"file": SITE["repo_site"]["file"], "line": 1})
    assert harness.causal_outcome(_ev(bad_line, [{"linked": True, "failed": True}]), {}, F) == "inconclusive"
    other = dict(SITE, exc="KeyError")
    assert harness.causal_outcome(_ev(other, [{"linked": True, "failed": True}]), {}, F) == "inconclusive"
