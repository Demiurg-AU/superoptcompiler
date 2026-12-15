"""C-02 FLAKE-01: deterministic SMT checks; UNKNOWN/RESOURCE_LIMIT/TIMEOUT/ERROR never become PASS."""
import z3

import verifier.ieee754_ulp_verifier as iv
from verifier.solver_policy import deterministic_check, new_solver


def _x_gt(bound):
    s = new_solver()
    x = z3.Real("x")
    s.add(x * x < 4, x > bound)
    return s


def test_identical_runs_identical_status_and_query():
    a = iv.prove_ieee754_dot_product_error_bound(k_len=32, dtype="bf16", max_abs_input=2.0)
    b = iv.prove_ieee754_dot_product_error_bound(k_len=32, dtype="bf16", max_abs_input=2.0)
    assert a["verdict"] == b["verdict"] == "PASS"
    assert [(r["status"], r["query_sha256"]) for r in a["solver_runs"]] == [(r["status"], r["query_sha256"]) for r in b["solver_runs"]]


def test_fresh_processes_use_identical_resources():
    """rlimit use depends only on query + z3 + parameters: identical across fresh processes (load-independent)."""
    import json
    import subprocess
    import sys
    code = ("import json, verifier.ieee754_ulp_verifier as iv; r = iv.prove_ieee754_dot_product_error_bound(k_len=32, dtype='bf16', max_abs_input=2.0); "
            "print(json.dumps([(x['status'], x['query_sha256'], x['attempts'][-1]['rlimit_used']) for x in r['solver_runs']]))")
    outs = [json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout) for _ in range(2)]
    assert outs[0] == outs[1] and all(o[0] == "UNSAT" for o in outs[0])


def test_unsat_and_sat_are_kept_apart():
    assert deterministic_check(_x_gt(5), "unsat_case")["status"] == "UNSAT"
    r = deterministic_check(_x_gt(1), "sat_case")
    assert r["status"] == "SAT" and "x" in r["attempts"][0]["model"]


def test_resource_limit_is_retried_once_then_abstains(monkeypatch):
    s = new_solver()
    a, b = z3.BitVecs("a b", 64)
    s.add(a * b == 0x123456789ABCDEF1, a > 1, b > 1, a < b)           # factoring: needs far more than 2000 units
    r = deterministic_check(s, "tiny_rlimit", rlimit=2000)
    assert r["status"] == "RESOURCE_LIMIT" and len(r["attempts"]) == 2
    assert r["attempts"][1]["rlimit_used"] >= r["attempts"][0]["rlimit_used"]


def _patched(monkeypatch, status):
    real = iv.deterministic_check

    def fake(s, name, rlimit=None):
        rec = real(s, name)
        if name == "qf_fp_finiteness":
            rec = dict(rec, status=status, attempts=[{"status": status, "model": "x = 1"}])
        return rec
    monkeypatch.setattr(iv, "deterministic_check", fake)


def test_unknown_like_statuses_abstain_never_pass(monkeypatch):
    for st in ("UNKNOWN", "RESOURCE_LIMIT", "TIMEOUT", "ENVIRONMENT_ERROR"):
        _patched(monkeypatch, st)
        r = iv.prove_ieee754_dot_product_error_bound(k_len=16, dtype="f32", max_abs_input=1.0)
        assert r["verdict"] == "ABSTAIN" and st in r["reason"], (st, r)
        monkeypatch.undo()


def test_sat_is_fail_with_model(monkeypatch):
    _patched(monkeypatch, "SAT")
    r = iv.prove_ieee754_dot_product_error_bound(k_len=16, dtype="f32", max_abs_input=1.0)
    assert r["verdict"] == "FAIL" and r["model"]


def test_false_bound_is_refuted():
    """Negative control on the real query: claim a Higham bound smaller than gamma_k*k*B^2 -> SAT."""
    s = new_solver()
    k, u, b = 128, z3.Q(1, 2 ** 24), 2
    g, err = z3.Reals("g err")
    s.add(g == (k * u) / (1 - k * u), err >= 0, err <= g * k * b * b, err > z3.Q(1, 10 ** 9))
    assert deterministic_check(s, "false_bound")["status"] == "SAT"


def test_independent_checker_distinguishes_unknown_from_refutation():
    import pytest
    from verifier.independent_smt_checker import build_smt2_proof_object, verify_smt2_proof_independently
    sat_obj = build_smt2_proof_object(_x_gt(1), "sat_case", logic="QF_NRA")
    with pytest.raises(RuntimeError, match="CHECK_FAILED"):
        verify_smt2_proof_independently(sat_obj)
    assert verify_smt2_proof_independently(build_smt2_proof_object(_x_gt(5), "unsat_case"))["verdict"] == "PASS"
