"""PORT-02e F13: witness chain on the PRODUCTION buffer ABI (MemRef descriptors with raw addresses,
row-slice views that die immediately, concurrent row-slice calls, strided views, in-place aliasing).
At 804f83d every case had written_roles=[] (M=NOT_TESTED) - the defect seen in OWNER-NATIVE-01."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import harness  # noqa: E402

F = "tests/witness_fixtures/wf_abi.py"
CASES = ["test_descriptor_whole", "test_descriptor_rowslice_views", "test_threaded_rowslices",
         "test_strided_column_block", "test_inplace_aliasing", "test_descriptor_result_ignored",
         "test_partially_unchanged_output"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    assert shutil.which("gdb") and shutil.which("gcc"), "needs gdb and gcc"
    out = tmp_path_factory.mktemp("abi")
    rows = harness.run(ROOT, [f"{F}::{c}" for c in CASES], ("avx2",), out)
    calls = {}
    for log in sorted(out.glob("*.jsonl")):
        for line in log.read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "call":
                calls.setdefault((log.stem, e["nodeid"].split("::")[-1]), []).append(e)
    return rows, calls


def _w(run, case):
    return run[0][f"{F}::{case}"]["witness"]


@pytest.mark.parametrize("case", CASES[:5])
def test_output_buffer_recognised_and_perturbation_detected(run, case):
    w = _w(run, case)
    assert w["N"] == "PASS" and w["C"] == "PASS", ("harness/environment broken", w)
    assert run[0][f"{F}::{case}"]["written_roles"], "F13: no written buffer recognised"
    assert w["M"] == "PASS", w


def test_every_rowslice_call_recognised(run):
    rec = run[1][("record", "test_descriptor_rowslice_views")]
    assert len(rec) == 2 and all(c["written_roles"] == ["k_madd#arg2"] for c in rec)


def test_concurrent_calls_serialized_and_all_recognised(run):
    rec = run[1][("record", "test_threaded_rowslices")]
    assert len(rec) == 6 and all(c["serialized"] and c["written_roles"] == ["k_madd#arg2"] for c in rec)


def test_strided_perturbation_lands_inside_the_view(run):
    p = [x for c in run[1].get(("perturb-0", "test_strided_column_block"), []) for x in c["perturbation"]]
    assert p and all(x["inside_view"] for x in p)
    rec = run[1][("record", "test_strided_column_block")][0]
    assert rec["written_dtypes"] == ["int32"]


def test_inplace_aliasing_is_reported(run):
    rec = run[1][("record", "test_inplace_aliasing")][0]
    assert ["arg0", "arg2"] in rec["aliased_with"]


def test_result_ignored_on_production_abi_is_rejected(run):
    w = _w(run, "test_descriptor_result_ignored")
    assert w["N"] == "PASS" and run[0][f"{F}::test_descriptor_result_ignored"]["written_roles"]
    assert w["M"] == "FAIL" and harness.verdict(w, ["B", "L", "C", "I", "K", "M", "N"]) == "FAILED"


def test_perturbed_element_is_one_the_call_changed(run):
    """C[0,0] is not changed by the call; the perturbed element must be one that the call wrote."""
    p = [x for c in run[1].get(("perturb-0", "test_partially_unchanged_output"), []) for x in c["perturbation"]]
    assert p and all(x["index"] != 0 for x in p)
