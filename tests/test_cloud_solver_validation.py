"""C-10 SOLVER-VALIDATION-01 preparation: SAT models checked against every assertion, UNSAT re-checked and
bound to the exact query, unproven axioms in Lean detected. Preparation only - not an acceptance."""
import shutil
from pathlib import Path

import pytest
import z3

from verifier import solver_validation as sv

LAKE = shutil.which("lake") or ("/opt/lean/bin/lake" if Path("/opt/lean/bin/lake").exists() else None)


def _capture(*constraints):
    x = z3.Int("x")
    with sv.capture() as recs:
        s = z3.Solver()
        for c in constraints:
            s.add(c(x))
        s.check()
    return recs[0], x


def test_sat_model_is_substituted_into_every_assertion():
    rec, _ = _capture(lambda x: x > 1, lambda x: x < 10)
    assert rec["result"] == "sat" and sv.validate_sat(rec)["status"] == "SAT_MODEL_VALID"


def test_lying_model_is_rejected():
    rec, x = _capture(lambda x: x > 5, lambda x: x < 10)
    other = z3.Solver()
    other.add(x == 2)
    other.check()
    rec["model"] = other.model()                         # a model of another query
    r = sv.validate_sat(rec)
    assert r["status"] == "SOLVER_MODEL_INVALID" and r["violated_assertions"] == [0]


def test_record_is_bound_to_its_exact_query():
    rec, x = _capture(lambda x: x > 5, lambda x: x < 3)
    with pytest.raises(ValueError, match="QUERY_BINDING_MISMATCH"):
        sv.check_binding(rec, [x > 5, x < 4])
    rec["assertions"] = [x > 5, x < 4]                   # edited after capture: hash no longer matches
    with pytest.raises(ValueError, match="QUERY_BINDING_MISMATCH"):
        sv.validate_unsat(rec)


def test_unsat_is_rechecked_in_a_fresh_process_and_proof_bound():
    rec, _ = _capture(lambda x: x > 5, lambda x: x < 3)
    r = sv.validate_unsat(rec)
    if not shutil.which("z3"):
        assert r["recheck"].startswith("NOT_TESTED")
        return
    assert r["status"] in ("UNSAT_RECHECKED_SAME_SOLVER", "UNSAT_CROSS_SOLVER")
    assert r["z3_proof_bound_to"] == rec["canonical_query_sha256"] and len(r["z3_proof_sha256"]) == 64
    assert r["proof_check"].startswith("NOT_TESTED")      # no independent checker: never claimed


def test_recheck_disagreement_is_disputed(monkeypatch):
    rec, _ = _capture(lambda x: x > 5, lambda x: x < 3)
    monkeypatch.setattr(sv, "_run_solver", lambda cmd, text, timeout=300: "sat")
    assert sv.validate_unsat(rec, z3_cli="z3", cvc5="")["status"] == "UNSAT_DISPUTED"


def test_repository_queries_validate():
    from frontend.gemm_avx512 import prove_gemm_tiling
    from frontend.rope_avx512 import prove_rope_isometry
    with sv.capture() as recs:
        prove_rope_isometry()
        prove_gemm_tiling(4, 16, 64)
    vals = sv.validate(recs)
    assert recs and all(v["status"] in ("UNSAT_RECHECKED_SAME_SOLVER", "UNSAT_CROSS_SOLVER", "SAT_MODEL_VALID",
                                        "UNSAT_SINGLE_SOLVER") for v in vals), vals
    assert not any(v["status"] in ("SOLVER_MODEL_INVALID", "UNSAT_DISPUTED") for v in vals)


def test_lean_proofs_use_standard_axioms_only():
    r = sv.lean_axiom_audit()
    if LAKE is None:
        assert r["status"] == "NOT_TESTED:LAKE_MISSING"
        return
    assert r["status"] == "CLEAN" and r["theorems"] > 0, {k: v for k, v in r.items() if k != "per_theorem"}


BAD_PROBE = r"""
import Lean
theorem c10_sorry : 1 = 2 := sorry
axiom c10_ax : 1 = 2
theorem c10_user_axiom : 1 = 2 := c10_ax
theorem c10_native : 10 < 20 := by native_decide
theorem c10_ok : 1 + 1 = 2 := rfl
open Lean in
#eval show Lean.Core.CoreM Unit from do
  for n in [`c10_sorry, `c10_user_axiom, `c10_native, `c10_ok] do
    let axs ← Lean.collectAxioms n
    IO.println s!"{n}|probe|{axs.toList}"
"""


def test_unproven_axioms_are_detected():
    if LAKE is None:
        assert sv.lean_axiom_audit()["status"] == "NOT_TESTED:LAKE_MISSING"
        return
    r = sv.lean_axiom_audit(probe=BAD_PROBE)
    assert r["status"] == "UNPROVEN_AXIOM"
    bad = r["unproven"]
    assert set(bad) == {"c10_sorry", "c10_user_axiom", "c10_native"}, bad
    assert "sorryAx" in bad["c10_sorry"]["unproven"] and "c10_ax" in bad["c10_user_axiom"]["unproven"]
    assert any("native_decide" in a or "ofReduceBool" in a for a in bad["c10_native"]["unproven"])   # Lean 4.36: auxiliary axiom


def test_pr031_pr032_inventory():
    assert sv.inventory_pr031_pr032()["status"] in ("NOT_PRESENT", "PRESENT")
