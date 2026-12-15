"""C-25: external proof check (ethos on cvc5 CPC proofs) of every query that cvc5 decided UNSAT in agreement with z3.

    python3 scripts/portability/smt_external_check.py OUT.json

Inputs: C-17 sweep (UNSAT_CROSS_SOLVER) + C-25 open register (UNSAT_CROSS_SOLVER / _VIA_TRANSLATION). Queries are
re-captured (z3) and matched by canonical_query_sha256; translated ones are re-translated (same translator).
Sequential, cvc5 and ethos each under a 2 GiB address-space limit and 300 s. EXTERNAL_CORRECT only when ethos
prints 'correct' with no trusted step; anything else stays open."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "portability"))


def main(out: Path, register: Path) -> dict:
    import solver_validation_sweep as sw
    from verifier import cpc_check as C
    from verifier import smt_translate as T
    from verifier import solver_validation as sv
    sweep = json.loads((ROOT / "evidence/portability/CLOUD2/C-17/sweep-cvc5.json").read_text())
    reg = json.loads(register.read_text())
    want = {}
    for r in sweep["rows"]:
        for v in r["results"]:
            if (v.get("cross") or {}).get("status") == "UNSAT_CROSS_SOLVER":
                want[v["canonical_query_sha256"]] = ("original", r["target"])
    for k, r in reg["rows"].items():
        if r["status"] == "UNSAT_CROSS_SOLVER":
            want[k] = ("original", r["target"])
        elif r["status"] == "UNSAT_CROSS_SOLVER_VIA_TRANSLATION":
            want[k] = ("translated", r["target"])
    names = {t for _, t in want.values()}
    texts = {}
    for name, fn in sw.targets():
        if name not in names:
            continue
        with sv.capture() as rr:
            fn()
        for x in rr:
            texts[x["canonical_query_sha256"]] = x["smt2"]
    rows = {}
    for k, (how, target) in sorted(want.items()):
        if k not in texts:
            rows[k] = {"target": target, "external": "NOT_TESTED", "reason": "QUERY_NOT_RECAPTURED"}
            continue
        smt2 = T.translate(texts[k])["smt2"] if how == "translated" else texts[k]
        t0 = time.time()
        res = C.check(smt2, timeout=300)
        rows[k] = {"target": target, "how": how, "seconds": round(time.time() - t0, 1), **res}
        print(k[:12], rows[k]["external"], rows[k].get("reason", ""), rows[k]["seconds"], flush=True)
    rep = {"what": __doc__.splitlines()[0], "queries": len(rows),
           "summary": dict(Counter(r["external"] for r in rows.values())), "rows": rows}
    out.write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    r = main(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(r["summary"]))
