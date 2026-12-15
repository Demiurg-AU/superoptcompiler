"""C-10 SOLVER-VALIDATION-01 preparation (not acceptance).

Every z3 check() made while `capture()` is active is recorded with the exact assertion set. Then:
  SAT    -> the model is substituted into EVERY assertion (model_completion=True); any assertion not true ->
            SOLVER_MODEL_INVALID.
  UNSAT  -> re-checked in a fresh z3 process on the SMT-LIB2 text with another seed (UNSAT_RECHECKED_SAME_SOLVER),
            by cvc5 if installed (UNSAT_CROSS_SOLVER); a z3 proof is produced in the fresh process and its sha256
            is bound to the query. Independent proof CHECKING is not available here: proof_check = NOT_TESTED.
  binding-> every record carries canonical_query_sha256 (s-expressions of the assertions, verifier/solver_policy);
            validate_* refuse a record whose hash does not match the solver/query it is applied to.
Lean   -> lean_axiom_audit(): collectAxioms for every theorem in SuperOpt.*; anything beyond
            {propext, Classical.choice, Quot.sound} is UNPROVEN_AXIOM (sorryAx, Lean.ofReduceBool, user axioms)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parents[1]
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def _canon(assertions) -> str:
    return hashlib.sha256("\n".join(a.sexpr() for a in assertions).encode()).hexdigest()


@contextlib.contextmanager
def capture():
    """Record every z3.Solver.check() (assertions + assumptions, result, model) while active."""
    records: list[dict] = []
    real = z3.Solver.check

    def check(self, *assumptions):
        r = real(self, *assumptions)
        asserts = list(self.assertions()) + [a for a in assumptions if isinstance(a, z3.ExprRef)]
        text = _smt2(self, assumptions)
        rec = {"result": str(r), "assertions": asserts, "canonical_query_sha256": _canon(asserts),
               "smt2": text, "smt2_sha256": hashlib.sha256(text.encode()).hexdigest()}
        if r == z3.sat:
            rec["model"] = self.model()
        records.append(rec)
        return r
    z3.Solver.check = check
    try:
        yield records
    finally:
        z3.Solver.check = real


def _smt2(s: z3.Solver, assumptions) -> str:
    t = z3.Solver(ctx=s.ctx)
    for a in s.assertions():
        t.add(a)
    for a in assumptions:
        if isinstance(a, z3.ExprRef):
            t.add(a)
    return t.to_smt2()


def check_binding(record: dict, assertions) -> None:
    got = _canon(list(assertions))
    if got != record["canonical_query_sha256"]:
        raise ValueError(f"QUERY_BINDING_MISMATCH:{record['canonical_query_sha256'][:12]}!={got[:12]}")


def validate_sat(record: dict) -> dict:
    check_binding(record, record["assertions"])
    m = record.get("model")
    if m is None:
        return {"status": "SOLVER_MODEL_MISSING"}
    bad = [i for i, a in enumerate(record["assertions"]) if not z3.is_true(m.eval(a, model_completion=True))]
    return {"status": "SAT_MODEL_VALID" if not bad else "SOLVER_MODEL_INVALID", "violated_assertions": bad,
            "canonical_query_sha256": record["canonical_query_sha256"]}


def _run_solver(cmd: list[str], text: str, timeout: int = 300) -> str:     # recheck budget = verifier wall cap
    try:
        r = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"ERROR:{type(e).__name__}"
    return (r.stdout or r.stderr).strip()


def validate_unsat(record: dict, z3_cli: str | None = None, cvc5: str | None = None) -> dict:
    check_binding(record, record["assertions"])
    z3_cli = z3_cli or shutil.which("z3")
    cvc5 = cvc5 if cvc5 is not None else shutil.which("cvc5")
    body = record["smt2"]
    out = {"status": "UNSAT_SINGLE_SOLVER", "canonical_query_sha256": record["canonical_query_sha256"],
           "smt2_sha256": hashlib.sha256(body.encode()).hexdigest(), "proof_check": "NOT_TESTED:no independent proof checker"}
    if not z3_cli:
        out["recheck"] = "NOT_TESTED:z3 CLI missing"
        return out
    rc = _run_solver([z3_cli, "-in"], "(set-option :smt.random_seed 7)\n(set-option :sat.random_seed 7)\n" + body)
    out["recheck_same_solver"] = rc.splitlines()[0] if rc else "EMPTY"
    proof = _run_solver([z3_cli, "-in"], "(set-option :produce-proofs true)\n" + body + "\n(get-proof)\n", timeout=60)
    lines = proof.splitlines()
    if not (lines and lines[0] == "unsat" and len(lines) > 1):
        out["z3_proof"] = "NOT_PRODUCED:" + (lines[0][:60] if lines else "EMPTY")
    else:
        out["z3_proof_sha256"] = hashlib.sha256("\n".join(lines[1:]).encode()).hexdigest()
        out["z3_proof_bound_to"] = record["canonical_query_sha256"]
    if out["recheck_same_solver"] == "unsat":
        out["status"] = "UNSAT_RECHECKED_SAME_SOLVER"
    elif out["recheck_same_solver"] == "sat":
        out["status"] = "UNSAT_DISPUTED"
    if cvc5:
        r2 = _run_solver([cvc5, "--lang=smt2"], body)
        out["recheck_cross_solver"] = r2.splitlines()[0] if r2 else "EMPTY"
        if out["recheck_cross_solver"] == "unsat" and out["status"] == "UNSAT_RECHECKED_SAME_SOLVER":
            out["status"] = "UNSAT_CROSS_SOLVER"
        elif out["recheck_cross_solver"] == "sat":
            out["status"] = "UNSAT_DISPUTED"
    else:
        out["recheck_cross_solver"] = "NOT_TESTED:cvc5 missing"
    return out


# ---- C-17: cvc5 as an independent solver (separate process) ----

def _cvc5(smt2: str, extra: list[str] | None = None, proofs: bool = False, timeout: int = 300) -> dict:
    import sys as _sys
    try:
        r = subprocess.run([_sys.executable, "-m", "verifier.cvc5_worker"], input=json.dumps(
            {"smt2": smt2, "extra": extra or [], "proofs": proofs}), capture_output=True, text=True, timeout=timeout,
            cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT"}
    if r.returncode != 0:
        return {"status": "ERROR", "stderr": r.stderr[-300:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def cvc5_available() -> bool:
    try:
        import cvc5  # noqa: F401
        return True
    except ImportError:
        return False


def model_equalities(record: dict) -> tuple[list[str], bool]:
    """(assert (= c v)) per constant of the z3 model; complete=False if the model has function interpretations."""
    m = record["model"]
    eqs, complete = [], True
    for d in m.decls():
        if d.arity() != 0:
            complete = False
            continue
        c = z3.Const(d.name(), d.range())
        eqs.append(f"(assert (= {c.sexpr()} {m[d].sexpr()}))")
    return eqs, complete


def cross_check(record: dict, proofs: bool = True) -> dict:
    """cvc5 on the exact recorded text; compared with the z3 verdict. Never upgrades a disagreement."""
    check_binding(record, record["assertions"])
    out = {"canonical_query_sha256": record["canonical_query_sha256"],
           "smt2_sha256": hashlib.sha256(record["smt2"].encode()).hexdigest(), "z3": record["result"]}
    if record.get("smt2_sha256") and out["smt2_sha256"] != record["smt2_sha256"]:
        return out | {"status": "QUERY_TEXT_TAMPERED"}
    if not cvc5_available():
        return out | {"status": "NOT_TESTED:cvc5 missing"}
    c = _cvc5(record["smt2"], proofs=proofs and record["result"] == "unsat")
    out["cvc5"] = c
    if c.get("assertions") is not None and c["assertions"] != len(record["assertions"]):
        return out | {"status": "QUERY_CORRESPONDENCE_MISMATCH"}
    if c["status"] not in ("sat", "unsat"):
        return out | {"status": f"CVC5_{c['status'].upper()}"}
    if record["result"] == "unsat":
        out["status"] = "UNSAT_CROSS_SOLVER" if c["status"] == "unsat" else "UNSAT_DISPUTED"
        out["external_proof_check"] = "NOT_TESTED:no external proof checker"
        return out
    if record["result"] == "sat":
        if c["status"] == "unsat":
            return out | {"status": "SAT_DISPUTED"}
        eqs, complete = model_equalities(record)
        m = _cvc5(record["smt2"], extra=eqs)
        out["model_check"] = m
        if m["status"] == "sat":
            out["status"] = "SAT_MODEL_CONFIRMED_CROSS_SOLVER" if complete else "SAT_MODEL_PARTIALLY_CONFIRMED"
        elif m["status"] == "unsat":
            out["status"] = "SOLVER_MODEL_REJECTED"
        else:
            out["status"] = f"CVC5_MODEL_{m['status'].upper()}"
        return out
    return out | {"status": "NO_VERDICT:" + record["result"]}


def validate(records: list[dict], **kw) -> list[dict]:
    res = []
    for r in records:
        if r["result"] == "sat":
            res.append(validate_sat(r))
        elif r["result"] == "unsat":
            res.append(validate_unsat(r, **kw))
        else:
            res.append({"status": "NO_VERDICT:" + r["result"], "canonical_query_sha256": r["canonical_query_sha256"]})
    return res


# ---- Lean ----

_AXIOM_PROBE = r"""
import Lean
import SuperOpt
open Lean in
#eval show Lean.Core.CoreM Unit from do
  let env ← getEnv
  for (n, ci) in env.constants.toList do
    if let some idx := env.getModuleIdxFor? n then
      let mod := env.header.moduleNames[idx.toNat]!
      if (mod.toString.splitOn "SuperOpt").length > 1 then
        if ci matches .thmInfo _ then
          let axs ← Lean.collectAxioms n
          IO.println s!"{n}|{mod}|{axs.toList}"
"""


def lean_axiom_audit(root: Path = ROOT, probe: str = _AXIOM_PROBE) -> dict:
    lake = shutil.which("lake") or "/opt/lean/bin/lake"
    if not Path(lake).exists():
        return {"status": "NOT_TESTED:LAKE_MISSING"}
    env = dict(os.environ, PATH=os.path.dirname(lake) + os.pathsep + os.environ.get("PATH", ""))
    b = subprocess.run([lake, "build"], cwd=root, capture_output=True, text=True, env=env, timeout=1800)
    if b.returncode != 0:
        return {"status": "BUILD_FAILED", "log": (b.stdout + b.stderr)[-2000:]}
    with tempfile.TemporaryDirectory(prefix="superopt-axioms-") as td:
        f = Path(td) / "Axioms.lean"
        f.write_text(probe)
        r = subprocess.run([lake, "env", "lean", str(f)], cwd=root, capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode != 0:
        return {"status": "PROBE_FAILED", "log": (r.stdout + r.stderr)[-2000:]}
    theorems = {}
    for line in r.stdout.splitlines():
        if line.count("|") != 2:
            continue
        name, mod, axs = line.split("|")
        ax = [a.strip() for a in axs.strip("[]").split(",") if a.strip()]
        theorems[name] = {"module": mod, "axioms": ax, "unproven": sorted(set(ax) - STANDARD_AXIOMS)}
    bad = {k: v for k, v in theorems.items() if v["unproven"]}
    return {"status": "UNPROVEN_AXIOM" if bad else ("CLEAN" if theorems else "NO_THEOREMS"),
            "theorems": len(theorems), "unproven": bad, "per_theorem": theorems,
            "lean_sources_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted((root / "lean").rglob("*.lean"))}}


def inventory_pr031_pr032(root: Path = ROOT) -> dict:
    hits = {}
    for tag in ("PR031", "PR032", "PR-031", "PR-032"):
        r = subprocess.run(["git", "grep", "-l", tag, "--", ".", ":(exclude)evidence/portability/CLOUD",
                            ":(exclude)verifier/solver_validation.py", ":(exclude)tests/test_cloud_solver_validation.py"],
                           cwd=root, capture_output=True, text=True)
        hits[tag] = r.stdout.split()
    present = any(hits.values())
    return {"status": "PRESENT" if present else "NOT_PRESENT", "files": hits}


if __name__ == "__main__":
    print(json.dumps({"lean": {k: v for k, v in lean_axiom_audit().items() if k != "per_theorem"},
                      "pr031_pr032": inventory_pr031_pr032()}, indent=1))
