"""C-25: register of the open SMT obligations left by C-17, worked through without double counting.

    python3 scripts/portability/smt_open_register.py OUT.json [TIMEOUT_S]

Groups (from evidence/portability/CLOUD2/C-17/sweep-cvc5.json): G1 cvc5 parse error (z3-only operator),
G2 cvc5 timeout at 300 s, G3 softmax queries that did not run (host characterization unavailable then).
Every query is keyed by canonical_query_sha256; intersections are computed first; each query ends with ONE status.
Statuses: UNSAT_CROSS_SOLVER, UNSAT_CROSS_SOLVER_VIA_TRANSLATION, DISPUTED, TIMEOUT, UNKNOWN, UNSUPPORTED, NOT_TESTED.
TIMEOUT / UNKNOWN / UNSUPPORTED / NOT_TESTED are open; none is a PASS."""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
C17 = ROOT / "evidence/portability/CLOUD2/C-17/sweep-cvc5.json"
OPEN_RX = re.compile(r"\((\*\*|fp\.to_ieee_bv)[ )]")


def groups() -> dict:
    sweep = json.loads(C17.read_text())
    g1, g2 = {}, {}
    for r in sweep["rows"]:
        for v in r["results"]:
            st = (v.get("cross") or {}).get("status")
            k = v["canonical_query_sha256"]
            if st == "CVC5_ERROR":
                g1[k] = r["target"]
            elif st == "CVC5_TIMEOUT":
                g2[k] = r["target"]
    return {"G1": g1, "G2": g2}


def capture_all() -> dict:
    """Re-capture the queries of the open targets plus the three host softmax queries (G3)."""
    import solver_validation_sweep as sw
    from verifier import solver_validation as sv
    g = groups()
    names = set(g["G1"].values()) | set(g["G2"].values())
    recs = {}
    for name, fn in sw.targets():
        if name not in names and "rho[host]" not in name:
            continue
        with sv.capture() as rr:
            fn()
        for r in rr:
            recs[r["canonical_query_sha256"]] = {"target": name, "record": r}
    return recs


def _cvc5(args):
    smt2, timeout = args
    from verifier import solver_validation as sv
    return sv._cvc5(smt2, proofs=True, timeout=timeout)


def run(out: Path, timeout: int = 900) -> dict:
    from verifier import smt_translate as T
    from verifier import solver_validation as sv
    g = groups()
    recs = capture_all()
    g3 = {k: v["target"] for k, v in recs.items() if "rho[host]" in v["target"]}
    keys = {"G1": set(g["G1"]), "G2": set(g["G2"]), "G3": set(g3)}
    inter = {f"{a}&{b}": sorted(keys[a] & keys[b]) for a, b in (("G1", "G2"), ("G1", "G3"), ("G2", "G3"))}
    missing = sorted((keys["G1"] | keys["G2"]) - set(recs))
    rows = {}
    jobs = []
    for k in sorted(keys["G1"] | keys["G2"] | keys["G3"]):
        if k not in recs:
            rows[k] = {"status": "NOT_TESTED", "reason": "QUERY_NOT_RECAPTURED"}
            continue
        rec = recs[k]["record"]
        row = {"target": recs[k]["target"], "groups": [n for n in ("G1", "G2", "G3") if k in keys[n]],
               "z3": rec["result"]}
        if OPEN_RX.search(rec["smt2"]):
            t = T.translate(rec["smt2"])
            row["translation"] = {kk: t[kk] for kk in ("operators", "fresh_symbols", "side_constraints", "float_sorts", "sha256")}
            row["lemma"] = {f"{e}/{s}": T.lemma_to_ieee_bv(e, s) for e, s in t["float_sorts"]}
            jobs.append((k, "translated", t["smt2"]))
        else:
            jobs.append((k, "original", rec["smt2"]))
        rows[k] = row
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_cvc5, [(s, timeout) for _, _, s in jobs]))
    for (k, how, _), c in zip(jobs, res):
        row = rows[k]
        row["cvc5"] = {kk: c.get(kk) for kk in ("status", "proof_sha256", "cvc5_internal_proof_check", "assertions")}
        row["cvc5_timeout_s"] = timeout
        st = c.get("status")
        if row["z3"] != "unsat":
            row["status"] = "NOT_TESTED"
            row["reason"] = f"z3 result {row['z3']}"
        elif how == "translated":
            lemma_ok = all(v == "unsat" for v in row.get("lemma", {}).values())
            row["status"] = ("UNSAT_CROSS_SOLVER_VIA_TRANSLATION" if st == "unsat" and lemma_ok else
                             "TRANSLATION_RELAXATION_SAT_INCONCLUSIVE" if st == "sat" else
                             "UNSUPPORTED" if not lemma_ok else st.upper())
        else:
            row["status"] = "UNSAT_CROSS_SOLVER" if st == "unsat" else "DISPUTED" if st == "sat" else st.upper()
        row["external_proof_check"] = "NOT_TESTED"
    from collections import Counter
    rep = {"what": __doc__.splitlines()[0], "intersections": inter, "missing": missing,
           "counts": {n: len(v) for n, v in keys.items()}, "unique_queries": len(rows),
           "summary": dict(Counter(r["status"] for r in rows.values())), "seconds": round(time.time() - t0, 1),
           "rows": rows}
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    r = run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 900)
    print(json.dumps({k: r[k] for k in ("intersections", "counts", "unique_queries", "summary", "seconds")}, indent=1))
