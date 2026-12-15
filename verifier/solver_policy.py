"""C-02 FLAKE-01: deterministic SMT checks.

z3's rlimit is a deterministic resource counter: same query + same z3 version + same parameters give the same
verdict regardless of machine load. Wall-clock time is only a safety net and is reported as TIMEOUT
(an environment condition, never a verdict). Only UNSAT can support a proof step."""
from __future__ import annotations

import hashlib
import threading

import z3

RLIMIT = 50_000_000
WALL_SAFETY_MS = 120_000
RETRY_FACTOR = 4
PARAMS = {"smt.random_seed": 0, "sat.random_seed": 0}
STATUSES = ("SAT", "UNSAT", "UNKNOWN", "RESOURCE_LIMIT", "TIMEOUT", "ENVIRONMENT_ERROR")


def new_solver(rlimit: int = RLIMIT) -> z3.Solver:
    s = z3.Solver()
    s.set("rlimit", rlimit)
    s.set("random_seed", 0)
    return s


def canonical_query_sha256(s: z3.Solver) -> str:
    """Hash of the assertions' s-expressions. to_smt2() names let-bound subterms after internal AST ids
    ($x24, ?x17 ...), which depend on how many terms the process created before - the same query prints
    differently in one process (observed). The s-expressions carry no such names."""
    return hashlib.sha256("\n".join(a.sexpr() for a in s.assertions()).encode()).hexdigest()


def _rlimit_count(s: z3.Solver) -> int | None:
    st = s.statistics()
    for k in st.keys():
        if k == "rlimit count":
            return int(st.get_key_value(k))
    return None


def _once(s: z3.Solver, rlimit: int) -> dict:
    s.set("rlimit", rlimit)
    timed_out = {"v": False}

    def _fire():
        timed_out["v"] = True
        z3.main_ctx().interrupt()
    timer = threading.Timer(WALL_SAFETY_MS / 1000, _fire)
    timer.start()
    try:
        r = s.check()
    except z3.Z3Exception as e:
        return {"status": "ENVIRONMENT_ERROR", "reason": str(e)[:200]}
    finally:
        timer.cancel()
    if r == z3.unsat:
        return {"status": "UNSAT"}
    if r == z3.sat:
        return {"status": "SAT", "model": str(s.model())[:2000]}
    why = s.reason_unknown()
    if timed_out["v"] or "canceled" in why:
        return {"status": "TIMEOUT", "reason": why}
    if "resource" in why or "rlimit" in why or "max." in why:
        return {"status": "RESOURCE_LIMIT", "reason": why}
    return {"status": "UNKNOWN", "reason": why}


def deterministic_check(s: z3.Solver, name: str, rlimit: int = RLIMIT) -> dict:
    """Check s with the deterministic policy; one preregistered retry on RESOURCE_LIMIT."""
    rec = {"name": name, "rlimit": rlimit, "params": PARAMS, "z3": z3.get_version_string(),
           "query_sha256": canonical_query_sha256(s), "smt2_text_sha256": hashlib.sha256(s.to_smt2().encode()).hexdigest(),
           "attempts": []}
    start = _rlimit_count(s) or 0
    res = _once(s, rlimit)
    res["rlimit_used"] = (_rlimit_count(s) or 0) - start
    rec["attempts"].append(res)
    if res["status"] == "RESOURCE_LIMIT":
        start2 = _rlimit_count(s) or 0
        res2 = _once(s, rlimit * RETRY_FACTOR)
        res2["rlimit_used"] = (_rlimit_count(s) or 0) - start2
        rec["attempts"].append(res2)
        res = res2
    rec["status"] = res["status"]
    return rec


def isolated_check_code(rlimit: int = RLIMIT) -> str:
    """Python source for an isolated z3 process (independent_smt_checker): same deterministic limits."""
    return ("import sys, z3; s = z3.Solver(); s.set('rlimit', %d); s.set('random_seed', 0); "
            "s.from_string(sys.stdin.read()); r = s.check(); "
            "w = s.reason_unknown() if r == z3.unknown else ''; print(str(r)); print(w); "
            "sys.exit(0 if r == z3.unsat else (3 if r == z3.sat else 4))" % rlimit)
