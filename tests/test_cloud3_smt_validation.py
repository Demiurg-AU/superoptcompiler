"""C-25: translation of z3-only operators (relaxation, UNSAT-sound), lemma, open-obligation register."""
import json
from pathlib import Path

import pytest
import z3

from verifier import smt_translate as T
from verifier import solver_validation as sv

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "evidence/portability/CLOUD3/C-25/open-register.json"
EXT = ROOT / "evidence/portability/CLOUD3/C-25/external-check.json"
OPEN = {"TIMEOUT", "UNKNOWN", "UNSUPPORTED", "NOT_TESTED", "TRANSLATION_RELAXATION_SAT_INCONCLUSIVE", "ERROR", "MEMOUT"}


def _q(body: str, decls: str) -> str:
    return f"{decls}\n(assert {body})\n(check-sat)\n"


def test_to_ieee_bv_unsat_query_is_decided_by_cvc5_after_translation():
    q = _q("(distinct (fp.to_ieee_bv (fp.max a b)) (fp.to_ieee_bv (fp.max a b)))",
           "(declare-fun a () (_ FloatingPoint 8 24))\n(declare-fun b () (_ FloatingPoint 8 24))")
    assert sv._cvc5(q)["status"] == "ERROR"                                     # cvc5 cannot parse it
    t = T.translate(q)
    assert t["operators"] == ["fp.to_ieee_bv"] and t["fresh_symbols"] == 1          # identical terms share b
    assert sv._cvc5(t["smt2"])["status"] == "unsat"


def test_translation_keeps_the_value_link_of_to_ieee_bv():
    # UNSAT only because the bits of 1.0f are 0x3f800000: needs the side constraint to_fp(b) = x
    q = _q("(and (= x ((_ to_fp 8 24) RNE 1.0)) (= (fp.to_ieee_bv x) #x00000000))",
           "(declare-fun x () (_ FloatingPoint 8 24))")
    s = z3.Solver()
    s.from_string(q)
    assert str(s.check()) == "unsat"
    assert sv._cvc5(T.translate(q)["smt2"])["status"] == "unsat"


def test_relaxation_never_turns_sat_into_unsat():
    q = _q("(= (fp.to_ieee_bv x) #x3f800000)", "(declare-fun x () (_ FloatingPoint 8 24))")
    t = T.translate(q)
    assert sv._cvc5(t["smt2"])["status"] == "sat"
    q2 = _q("(and (= (** 2 k) 8) (<= 0 k 10))", "(declare-fun k () Int)")
    assert sv._cvc5(T.translate(q2)["smt2"])["status"] == "sat"


def test_power_translation_unsat_case():
    q = _q("(and (= (** 2 k) 3) (<= 0 k 10))", "(declare-fun k () Int)")
    s = z3.Solver()
    s.from_string(q)
    assert str(s.check()) == "unsat"
    assert sv._cvc5(T.translate(q)["smt2"])["status"] == "unsat"


@pytest.mark.parametrize("eb,sb", [(8, 24), (11, 53)])
def test_roundtrip_lemma(eb, sb):
    assert T.lemma_to_ieee_bv(eb, sb) == "unsat"


def test_register_counts_each_query_once_and_never_upgrades_open_statuses():
    reg = json.loads(REG.read_text())
    assert all(v == [] for v in reg["intersections"].values())
    assert reg["unique_queries"] == len(reg["rows"]) == reg["counts"]["G1"] + reg["counts"]["G2"] + reg["counts"]["G3"]
    for k, r in reg["rows"].items():
        st = r["status"]
        last = r["cvc5_final"]["status"]
        if last != "unsat" or r["z3"] != "unsat":
            assert st in OPEN, (k, st)
        if st.startswith("UNSAT_"):
            assert last == "unsat" and r["z3"] == "unsat", k
        if st == "UNSAT_CROSS_SOLVER_VIA_TRANSLATION":
            assert r["translation"] and all(v == "unsat" for v in r["lemma"].values())
        if st == "UNSAT_CROSS_SOLVER":
            assert "translation" not in r
        assert r["external_proof_check"] == "NOT_TESTED" or r["external_proof_check"].startswith("EXTERNAL_")


# ---- external proof check (ethos, separate program; cvc5's internal check is not counted) ----
from verifier import cpc_check as C  # noqa: E402

UNSAT_Q = "(declare-fun x () Int)\n(assert (> x 5))\n(assert (< x 3))\n(check-sat)\n"
OTHER_Q = "(declare-fun x () Int)\n(assert (> x 5))\n(assert (< x 4))\n(check-sat)\n"


def _proof(q):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", C._WORKER], input=q, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])["proof"]


def test_ethos_is_present_and_pinned():
    # the CI job builds it with scripts/portability/build_ethos.sh; absence is a FAILURE, not a skip.
    # Pinned by SOURCE commit (binary hashes differ between compilers); the evidence records one binary hash.
    import subprocess
    assert C.ethos() is not None
    head = subprocess.run(["git", "-C", str(C.ETHOS_DIR / "ethos"), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert head == "74756fb0c4a8be42e0867c4fb718c012172d5507"
    ext = json.loads(EXT.read_text())
    assert len({r.get("ethos_sha256") for r in ext["rows"].values()}) == 1


def test_external_check_accepts_a_valid_proof_bound_to_its_query():
    assert C.check(UNSAT_Q)["external"] == "EXTERNAL_CORRECT"


def test_negative_control_proof_of_a_different_query_is_rejected():
    # same shape, valid proof, but its assumptions are not the assertions of OTHER_Q
    assert C.check_proof(_proof(UNSAT_Q), OTHER_Q)["external"] == "EXTERNAL_ERROR"


def test_negative_control_tampered_assumption_is_rejected():
    p = _proof(UNSAT_Q)
    assert "(assume @p2 (< x 3))" in p
    assert C.check_proof(p.replace("(assume @p2 (< x 3))", "(assume @p2 (< x 30))"), UNSAT_Q)["external"] == "EXTERNAL_ERROR"


def test_reference_rewrites_are_definitional_and_a_wrong_one_is_caught():
    q = ("(declare-fun a () (_ FloatingPoint 11 53))\n(declare-fun c25_ieee_0 () (_ BitVec 64))\n"
         "(assert (= ((_ to_fp 11 53) c25_ieee_0) a))\n(assert (fp.lt a (_ +zero 11 53)))\n"
         "(assert (not (fp.lt a (_ +zero 11 53))))\n(check-sat)\n")
    t, done = C.reference_text(q)
    assert "(fp #b0 #b00000000000 #b" + "0" * 52 + ")" in t and "to_fp_bv" in t and len(done) == 2
    p = _proof(q)
    assert C.check_proof(p, q)["external"] == "EXTERNAL_CORRECT"
    wrong = q.replace("(not (fp.lt a (_ +zero 11 53)))", "(not (fp.lt a (_ -zero 11 53)))")
    assert C.check_proof(p, wrong)["external"] == "EXTERNAL_ERROR"


def test_external_register_never_counts_incomplete_or_untested_as_correct():
    ext = json.loads(EXT.read_text())
    reg = json.loads(REG.read_text())
    for k, r in ext["rows"].items():
        if r["external"] == "EXTERNAL_CORRECT":
            assert r["ethos_output"] == "correct" and r["trusted_steps"] == 0 and r["assumptions_bound_by"] == "ethos-reference", k
        if r["trusted_steps"]:
            assert r["external"] != "EXTERNAL_CORRECT", k
    for k, r in reg["rows"].items():
        if r["external_proof_check"] == "EXTERNAL_CORRECT":
            assert ext["rows"][k]["external"] == "EXTERNAL_CORRECT" and r["status"].startswith("UNSAT_"), k
