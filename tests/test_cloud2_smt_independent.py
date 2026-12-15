"""C-17: cvc5 (separate process) checks z3 verdicts: SAT models, UNSAT claims, correspondence with the exact
query, disagreements. A z3 re-run is never counted as independent."""
import hashlib

import pytest
import z3

from verifier import solver_validation as sv



def _cap(build):
    with sv.capture() as recs:
        s = z3.Solver()
        build(s)
        s.check()
    return recs[0]


def _x():
    return z3.Int("x")


def test_unsat_confirmed_by_cvc5_with_internal_proof_check():
    x = _x()
    r = sv.cross_check(_cap(lambda s: s.add(x > 5, x < 3)))
    if not sv.cvc5_available():
        assert r["status"] == "NOT_TESTED:cvc5 missing"
        return
    assert r["status"] == "UNSAT_CROSS_SOLVER" and r["cvc5"]["cvc5_internal_proof_check"] == "PASS"
    assert r["external_proof_check"].startswith("NOT_TESTED")


def test_sat_model_confirmed_by_cvc5():
    x = _x()
    r = sv.cross_check(_cap(lambda s: s.add(x > 1, x < 10)))
    assert r["status"] in ("SAT_MODEL_CONFIRMED_CROSS_SOLVER", "NOT_TESTED:cvc5 missing")


def test_lying_model_is_rejected_by_cvc5():
    x = _x()
    rec = _cap(lambda s: s.add(x > 5, x < 10))
    o = z3.Solver()
    o.add(x == 2)
    o.check()
    rec["model"] = o.model()
    r = sv.cross_check(rec)
    assert r["status"] in ("SOLVER_MODEL_REJECTED", "NOT_TESTED:cvc5 missing")


def test_false_unsat_claim_is_disputed():
    """Unsigned 8-bit x + 1 > x is NOT valid (x = 255): its negation is sat. A solver claiming unsat is refuted."""
    x = z3.BitVec("x", 8)
    rec = _cap(lambda s: s.add(z3.Not(z3.UGT(x + 1, x))))
    assert rec["result"] == "sat"
    rec["result"] = "unsat"                                     # a lying first solver
    r = sv.cross_check(rec)
    assert r["status"] in ("UNSAT_DISPUTED", "NOT_TESTED:cvc5 missing")


def test_edited_query_text_is_refused():
    x = _x()
    rec = _cap(lambda s: s.add(x > 5, x < 3))
    rec["smt2"] = rec["smt2"].replace("(> x 5)", "(>= x 5)")
    assert sv.cross_check(rec)["status"] == "QUERY_TEXT_TAMPERED"


def test_dropped_assertion_breaks_correspondence():
    x = _x()
    rec = _cap(lambda s: s.add(x > 5, x < 3))
    assert "(assert\n (< x 3))\n" in rec["smt2"]
    rec["smt2"] = rec["smt2"].replace("(assert\n (< x 3))\n", "")
    rec["smt2_sha256"] = hashlib.sha256(rec["smt2"].encode()).hexdigest()   # a capture bug, not an edit
    r = sv.cross_check(rec)
    assert r["status"] in ("QUERY_CORRESPONDENCE_MISMATCH", "NOT_TESTED:cvc5 missing")


def test_meaning_change_changes_the_verdict():
    x = _x()
    rec = _cap(lambda s: s.add(x > 5, x < 6))                   # unsat over the integers
    rec["smt2"] = rec["smt2"].replace("(< x 6)", "(<= x 6)")     # now sat: x = 6
    rec["smt2_sha256"] = hashlib.sha256(rec["smt2"].encode()).hexdigest()
    r = sv.cross_check(rec)
    assert r["status"] in ("UNSAT_DISPUTED", "NOT_TESTED:cvc5 missing")


def test_floating_point_query_agrees():
    from verifier.solver_policy import new_solver
    a = z3.FP("a", z3.Float32())
    with sv.capture() as recs:
        s = new_solver()
        s.add(z3.fpIsNormal(a), z3.fpGT(a, z3.FPVal(1.0, z3.Float32())), z3.fpLT(a, z3.FPVal(1.0, z3.Float32())))
        s.check()
    r = sv.cross_check(recs[0])
    assert r["status"] in ("UNSAT_CROSS_SOLVER", "NOT_TESTED:cvc5 missing")


def test_z3_recheck_is_never_called_cross_solver(monkeypatch):
    x = _x()
    rec = _cap(lambda s: s.add(x > 5, x < 3))
    monkeypatch.setattr(sv, "cvc5_available", lambda: False)
    assert sv.validate_unsat(rec, cvc5="")["status"] in ("UNSAT_RECHECKED_SAME_SOLVER", "UNSAT_SINGLE_SOLVER")
    assert sv.cross_check(rec)["status"] == "NOT_TESTED:cvc5 missing"
