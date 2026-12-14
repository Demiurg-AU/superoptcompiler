"""INT F11/F10/F16: causal verification in the witness chain.

F11  M=PASS only if the mutated run fails at a REGISTERED numeric assertion (and the unmutated run passed).
F10  ISA_EXECUTION / ISA_OUTPUT_STORE / ISA_COMPUTATION are separate; the last two need a causal register
     perturbation under gdb; a vector store of a scalar-computed result is not ISA_COMPUTATION.
F16  computation_expected x isa_expectation from the generator contract; only a contract violation fails."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import harness  # noqa: E402
import isa_expectation  # noqa: E402
from isa_roles import instruction_class  # noqa: E402
from numeric_assertions import numeric_lines  # noqa: E402

from scripts.portability.owner_gate import _row_verdict, _with_expectation, T5_WITNESSES  # noqa: E402

F = "tests/witness_fixtures/wf_causal.py"
FC = "tests/witness_fixtures/wf_cases.py"
CASES = ["test_vadd", "test_scalar_vcopy", "test_foreign_exception_on_mismatch", "test_non_numeric_assert",
         "test_fails_without_mutation", "test_empty_call", "test_scalar_claimed_library_runs_avx2"]


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    assert shutil.which("gdb") and shutil.which("gcc") and shutil.which("objdump"), "needs gdb, gcc, objdump"
    out = tmp_path_factory.mktemp("causal")
    r = harness.run(ROOT, [f"{F}::{c}" for c in CASES], ("avx",), out)
    r.update(harness.run(ROOT, [f"{FC}::{c}" for c in ("test_genuine", "test_scalar_tail_only",
                                                         "test_symbol_without_required_isa")], ("avx2",), out / "cases"))
    return r


def _r(rows, case, f=F):
    return rows[f"{f}::{case}"]


# ---- F11 ----

def test_registry_marks_numeric_not_string_asserts():
    src = (ROOT / F).read_text().splitlines()
    lines = set(numeric_lines(ROOT / F))
    num = [i + 1 for i, l in enumerate(src) if "assert np.array_equal(_run(\"k_vadd\", A, B), A + B)" in l]
    strc = [i + 1 for i, l in enumerate(src) if "assert str(c.tolist())" in l]
    assert num and set(num) <= lines and strc and not set(strc) & lines


def test_genuine_numeric_failure_is_causal(rows):
    w = _r(rows, "test_vadd")["witness"]
    assert w["N"] == "PASS" and w["M"] == "PASS", w


@pytest.mark.parametrize("case", ["test_foreign_exception_on_mismatch", "test_non_numeric_assert"])
def test_foreign_failure_is_never_m_pass(rows, case):
    r = _r(rows, case)
    assert r["witness"]["N"] == "PASS" and r["written_roles"], r["witness"]
    assert r["witness"]["M"] == "NOT_TESTED" and set(r["perturbation"].values()) == {"inconclusive"}, r["perturbation"]


def test_failing_test_has_no_m_claim(rows):
    w = _r(rows, "test_fails_without_mutation")["witness"]
    assert w["N"] == "FAIL" and w["M"] == "NOT_TESTED"


# ---- F10 ----

def test_zero_idiom_and_moves_are_not_arithmetic():
    assert instruction_class("vpxor %ymm0,%ymm0,%ymm0") == "ZERO_IDIOM"
    assert instruction_class("vxorps %xmm3,%xmm3,%xmm3") == "ZERO_IDIOM"
    assert instruction_class("vpxor %ymm1,%ymm0,%ymm0") == "ARITH"
    assert instruction_class("vmovdqu (%rsi),%ymm0") == "MOVE"
    assert instruction_class("vmovdqu %ymm0,(%rdx,%rax,1)") == "STORE"
    assert instruction_class("vpermi2d %zmm1,%zmm2,%zmm3") == "MOVE"


def test_vector_computation_is_causal(rows):
    lv = _r(rows, "test_vadd")["isa_levels"]
    assert lv["ISA_EXECUTION"] == "PASS" and lv["ISA_COMPUTATION"] == "PASS" and lv["ISA_OUTPUT_STORE"] == "PASS", lv
    p = [t["gdb"]["perturbed"] for t in lv["ISA_COMPUTATION_detail"] if t["outcome"] == "causal"]
    assert p and instruction_class(p[0]["insn"]) == "ARITH"


def test_vector_store_of_scalar_result_is_not_computation(rows):
    """The auditor's case: vector store executed and causal, computation scalar."""
    lv = _r(rows, "test_scalar_vcopy")["isa_levels"]
    assert lv["ISA_EXECUTION"] == "PASS" and lv["ISA_OUTPUT_STORE"] == "PASS", lv
    assert lv["ISA_COMPUTATION"] == "NOT_TESTED", lv
    assert all(t["gdb"]["status"] == "NO_INSTANCE" for t in lv["ISA_COMPUTATION_detail"])


def test_causal_levels_need_a_passing_test(rows):
    lv = _r(rows, "test_fails_without_mutation")["isa_levels"]
    assert lv["ISA_COMPUTATION"] == "NOT_TESTED" and lv["ISA_OUTPUT_STORE"] == "NOT_TESTED"


# ---- F16 ----

def test_scalar_tail_is_optional_not_a_failure(rows):
    r = _r(rows, "test_scalar_tail_only", FC)
    assert r["witness"]["I"] == "FAIL"                                  # factual, unchanged (PORT-02d)
    assert r["witness"]["I_EXPECTATION"] == "PASS", r["isa_expectation"]
    assert {c["isa_expectation"] for c in r["isa_expectation"]["calls"]} == {"OPTIONAL"}


def test_full_vector_problem_requires_isa(rows):
    r = _r(rows, "test_genuine", FC)
    assert {c["isa_expectation"] for c in r["isa_expectation"]["calls"]} == {"REQUIRED"}
    assert r["witness"]["I"] == "PASS" and r["witness"]["I_EXPECTATION"] == "PASS"


def test_scalar_library_without_vector_isa_meets_its_contract(rows):
    r = _r(rows, "test_symbol_without_required_isa", FC)
    assert r["witness"]["I"] == "FAIL" and r["witness"]["I_EXPECTATION"] == "PASS"


def test_empty_problem_expects_no_computation(rows):
    r = _r(rows, "test_empty_call")
    assert {c["computation_expected"] for c in r["isa_expectation"]["calls"]} == {"NO"}
    assert r["witness"]["I_EXPECTATION"] == "PASS"


def test_forbidden_vector_isa_executed_fails(rows):
    r = _r(rows, "test_scalar_claimed_library_runs_avx2")
    assert r["witness"]["I"] == "PASS" and r["witness"]["I_EXPECTATION"] == "FAIL", r["isa_expectation"]


def test_unknown_contract_keeps_factual_i():
    ev = {"event": "call", "lib": "/x/gemm.so", "elements": {"written_max": 4096, "written_itemsize": 4, "args": [], "descriptor_elements": []}}
    e = isa_expectation.test_expectation([ev], executed=False)
    assert e["I_EXPECTATION"] == "NOT_TESTED" and e["calls"][0]["isa_expectation"] == "UNKNOWN"
    w = {"B": "PASS", "L": "PASS", "C": "PASS", "I": "FAIL", "K": "PASS", "I_EXPECTATION": "NOT_TESTED"}
    assert _row_verdict(_with_expectation(w), T5_WITNESSES) == "FAILED"            # gate keeps the factual I


def test_gate_uses_contract_where_it_decides():
    w = {"B": "PASS", "L": "PASS", "C": "PASS", "I": "FAIL", "K": "PASS", "I_EXPECTATION": "PASS"}
    assert _row_verdict(_with_expectation(w), T5_WITNESSES) == "WITNESSED"
    w["I"], w["I_EXPECTATION"] = "PASS", "FAIL"
    assert _row_verdict(_with_expectation(w), T5_WITNESSES) == "FAILED"
