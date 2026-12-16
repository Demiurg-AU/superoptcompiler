"""C-25: EXTERNAL proof check of cvc5 UNSAT results.

cvc5 (own process) emits a CPC proof (Eunoia); ethos — a separate program, built from source at the version cvc5
1.5.0 pins — re-checks it against the CPC signature of cvc5-1.5.0. cvc5's internal check-proofs is NOT used here and
is never counted as external. Results: EXTERNAL_CORRECT (ethos prints 'correct'), EXTERNAL_INCOMPLETE (trusted
steps), EXTERNAL_ERROR (checker rejects / cannot parse), NOT_TESTED (no proof, cvc5 not unsat, checker absent).
Assumption correspondence is checked BY ETHOS (reference mode): ethos reads the query file and rejects any (assume ...)
that is not one of its assertions. (The earlier count/declaration heuristic did not bind assumptions to the query;
it is kept only as recorded fields.)"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ETHOS_DIR = Path(os.environ.get("SUPEROPT_ETHOS_DIR", "/tmp/ext"))
_WORKER = r'''
import cvc5, sys, json
smt2 = sys.stdin.read()
if "(set-logic" not in smt2: smt2 = "(set-logic ALL)\n" + smt2
tm = cvc5.TermManager(); s = cvc5.Solver(tm)
s.setOption("produce-proofs", "true"); s.setOption("proof-format-mode", "cpc")
p = cvc5.InputParser(s); p.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, smt2, "q"); sm = p.getSymbolManager()
r = None
while True:
    c = p.nextCommand()
    if c.isNull(): break
    if str(c).startswith("(check-sat"):
        r = s.checkSat(); break
    c.invoke(s, sm)
if r is None or not r.isUnsat():
    print(json.dumps({"status": "sat" if r is not None and r.isSat() else "unknown"})); sys.exit(0)
t = s.proofToString(s.getProof()[0]); t = (t.decode() if isinstance(t, bytes) else t).strip()
if t.startswith("(") and t.endswith(")"): t = t[1:-1]
print(json.dumps({"status": "unsat", "proof": t}))
'''


def ethos() -> Path | None:
    p = ETHOS_DIR / "ethos" / "build" / "src" / "ethos"
    return p if p.exists() else None


def signatures() -> list[Path]:
    base = ETHOS_DIR / "cvc5src" / "proofs" / "eo" / "cpc"
    return [base / "Cpc.eo", base / "expert" / "CpcExpert.eo"]


def _limit(mem_bytes):
    def f():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    return f


def check(smt2: str, timeout: int = 900, mem_bytes: int = 2 * 1024 ** 3) -> dict:
    eb = ethos()
    if eb is None:
        return {"external": "NOT_TESTED", "reason": "ETHOS_MISSING"}
    try:
        r = subprocess.run([sys.executable, "-c", _WORKER], input=smt2, capture_output=True, text=True, timeout=timeout,
                           preexec_fn=_limit(mem_bytes))
    except subprocess.TimeoutExpired:
        return {"external": "NOT_TESTED", "reason": "CVC5_TIMEOUT"}
    if r.returncode != 0:
        why = "CVC5_MEMOUT" if ("bad_alloc" in r.stderr or "MemoryError" in r.stderr or r.returncode < 0) else "CVC5_ERROR"
        return {"external": "NOT_TESTED", "reason": why + ":" + r.stderr[-200:]}
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if out["status"] != "unsat":
        return {"external": "NOT_TESTED", "reason": f"CVC5_{out['status'].upper()}"}
    return check_proof(out["proof"], smt2, timeout=timeout, mem_bytes=mem_bytes)


_DECL = re.compile(r"\((?:declare-fun (\S+) \(\)|declare-const (\S+) )")


_FPCONST = re.compile(r"\(_ ([+-])(zero|oo) (\d+) (\d+)\)")
_TOFP_BV = re.compile(r"\(\(_ to_fp (\d+) (\d+)\) (c25_ieee_\d+)\)")


def reference_text(smt2: str) -> tuple[str, list[str]]:
    """The query as ethos reads it. Two DEFINITIONAL rewrites into the CPC dialect, both recorded per query:
    (_ +zero/-zero/+oo/-oo e s) -> its SMT-LIB FP bit-pattern literal (fp sign exponent significand);
    ((_ to_fp e s) c25_ieee_N) (one bit-vector argument = IEEE-754 reinterpretation; only our translator's fresh
    symbols) -> ((_ to_fp_bv e s) c25_ieee_N), which is how cvc5 prints the same kind in its proofs.
    Nothing else is changed."""
    done = []

    def fp(m):
        sign, kind, e, sb = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        done.append(f"{m.group(0)}")
        ex = ("0" if kind == "zero" else "1") * e
        return f"(fp #b{'0' if sign == '+' else '1'} #b{ex} #b{'0' * (sb - 1)})"

    t = _FPCONST.sub(fp, smt2)
    n = len(_TOFP_BV.findall(t))
    t = _TOFP_BV.sub(r"((_ to_fp_bv \1 \2) \3)", t)
    if n:
        done.append(f"to_fp(bv)->to_fp_bv x{n}")
    return (t if "(set-logic" in t else "(set-logic ALL)\n" + t), sorted(set(done))


def _with_reference(proof: str, ref: Path, smt2: str) -> str:
    """ethos 'reference' mode: the query file itself is read by ethos and every (assume ...) of the proof must be one
    of ITS assertions. The query supplies the declarations, so the proof's own re-declarations of the same symbols
    (which would create fresh, different symbols) are removed; nothing else in the proof is touched."""
    names = {a or b for a, b in _DECL.findall(smt2)}
    keep = [l for l in proof.splitlines()
            if not (l.startswith("(declare-const ") and l.split()[1] in names)]
    return ("".join(f'(include "{s}")\n' for s in signatures()) + f'(reference "{ref}")\n' + "\n".join(keep) + "\n")


def check_proof(proof: str, smt2: str, timeout: int = 900, mem_bytes: int = 2 * 1024 ** 3) -> dict:
    eb = ethos()
    if eb is None:
        return {"external": "NOT_TESTED", "reason": "ETHOS_MISSING"}
    decl_q = {a or b for a, b in _DECL.findall(smt2)}
    decl_p = set(re.findall(r"\(declare-const (\S+) ", proof))
    n_assume = len(re.findall(r"\(assume ", proof))
    n_assert = smt2.count("(assert")
    trust = len(re.findall(r":rule trust|\btrust\b", proof))
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "query.smt2"
        rtext, norm = reference_text(smt2)
        q.write_text(rtext)
        f = Path(td) / "proof.cpc"
        f.write_text(_with_reference(proof, q, smt2))
        try:
            e = subprocess.run([str(eb), str(f)], capture_output=True, text=True, timeout=timeout,
                               preexec_fn=_limit(mem_bytes))
            msg = (e.stdout + e.stderr).strip().splitlines()[-1:] or [""]
            rc = e.returncode
        except subprocess.TimeoutExpired:
            return {"external": "NOT_TESTED", "reason": "ETHOS_TIMEOUT", "rejection_class": "CHECKER_ABORT"}
    res = {"proof_sha256": hashlib.sha256(proof.encode()).hexdigest(), "proof_bytes": len(proof),
           "assume_steps": n_assume, "query_assertions": n_assert, "trusted_steps": trust,
           "declarations_covered": decl_q <= decl_p, "assumptions_bound_by": "ethos-reference",
           "reference_rewrites": norm,
           "ethos_output": msg[0][:200], "ethos_exit_code": rc,
           "ethos_sha256": hashlib.sha256(eb.read_bytes()).hexdigest()}
    return res | classify_ethos(rc, msg[0], trust)


def classify_ethos(rc, last_line: str, trusted_steps: int) -> dict:
    """AUD-P3-03/04: exit code AND text. ethos 0.3.0 prints 'correct' with exit 0, and on ANY rejection prints
    'Error: ...' and aborts (SIGABRT, rc -6) - so the exit code alone cannot tell a rejected proof from a crash.
      EXTERNAL_CORRECT       rc == 0, last line exactly 'correct', no trusted step
      EXTERNAL_INCOMPLETE    rc == 0 and 'incomplete', or 'correct' with trusted steps
      PROOF_BINDING_REJECTED an (assume ...) is not an assertion of the referenced query
      PROOF_REJECTED         a step does not check (unknown or failing rule)
      PROOF_MALFORMED        the proof text does not parse
      CHECKER_ABORT          killed / signal / no 'Error:' diagnosis / output that contradicts the exit code
    Only EXTERNAL_CORRECT is a check; everything else stays open."""
    t = (last_line or "").strip()
    if rc == 0 and t == "correct":
        return {"external": "EXTERNAL_CORRECT" if trusted_steps == 0 else "EXTERNAL_INCOMPLETE", "rejection_class": None}
    if rc == 0 and t == "incomplete":
        return {"external": "EXTERNAL_INCOMPLETE", "rejection_class": None}
    if t.startswith("Error:"):
        if "was not part of the referenced assertions" in t:
            cls = "PROOF_BINDING_REJECTED"
        elif re.search(r"Expected |Unexpected |parse|unterminated|EOF", t):
            cls = "PROOF_MALFORMED"
        else:
            cls = "PROOF_REJECTED"
        return {"external": "EXTERNAL_ERROR", "rejection_class": cls}
    return {"external": "EXTERNAL_ERROR", "rejection_class": "CHECKER_ABORT",
            "abort_detail": f"rc={rc}; last line {t[:120]!r}"}
