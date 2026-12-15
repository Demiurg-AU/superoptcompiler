"""C-06 F10: executed vector instructions that do not compute the checked result never give ISA_COMPUTATION=PASS."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import harness  # noqa: E402

F = "tests/witness_fixtures/wf_f10_counter.py"
POS = "tests/witness_fixtures/wf_causal.py::test_vadd"
CASES = ["unused", "zero", "aux", "overwritten", "scratch"]
STORE_NOT_REACHING_OUTPUT = ["overwritten", "scratch"]


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    assert shutil.which("gdb") and shutil.which("gcc") and shutil.which("objdump"), "needs gdb, gcc, objdump"
    out = tmp_path_factory.mktemp("c06")
    return harness.run(ROOT, [f"{F}::test_{c}" for c in CASES] + [POS], ("avx",), out)


@pytest.mark.parametrize("case", CASES)
def test_counterexample_executes_but_does_not_compute(rows, case):
    r = rows[f"{F}::test_{case}"]
    lv = r["isa_levels"]
    assert r["witness"]["N"] == "PASS" and lv["ISA_EXECUTION"] == "PASS", (r["witness"], lv)
    assert lv["ISA_COMPUTATION"] != "PASS", lv


@pytest.mark.parametrize("case", STORE_NOT_REACHING_OUTPUT)
def test_store_not_reaching_output_is_not_output_store(rows, case):
    assert rows[f"{F}::test_{case}"]["isa_levels"]["ISA_OUTPUT_STORE"] != "PASS"


def test_positive_control_still_computes(rows):
    lv = rows[POS]["isa_levels"]
    assert lv["ISA_COMPUTATION"] == "PASS" and lv["ISA_OUTPUT_STORE"] == "PASS", lv


@pytest.mark.parametrize("case", ["unused", "aux", "overwritten", "scratch"])
def test_perturbation_was_really_applied(rows, case):
    """The NOT_TESTED verdict must come from an applied perturbation that did not change the result,
    not from a perturbation that never happened."""
    d = rows[f"{F}::test_{case}"]["isa_levels"]["ISA_COMPUTATION_detail"]
    assert d and all(t["gdb"]["status"] == "PERTURBED" and t["outcome"] == "passed" for t in d), d


def test_zero_idiom_is_never_a_computation_instance(rows):
    d = rows[f"{F}::test_zero"]["isa_levels"]["ISA_COMPUTATION_detail"]
    assert [t["gdb"]["status"] for t in d] == ["NO_INSTANCE"], d
