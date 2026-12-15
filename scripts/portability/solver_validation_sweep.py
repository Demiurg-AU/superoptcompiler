"""C-10: run every argument-free prove_* of frontend/ and verifier/ plus the C-03 numeric z3 checks under
verifier.solver_validation.capture(), validate every captured query, write a JSON report.
Usage: python3 scripts/portability/solver_validation_sweep.py OUT.json"""
import importlib
import inspect
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verifier import solver_validation as sv  # noqa: E402


def targets():
    for f in sorted(list((ROOT / "frontend").glob("*.py")) + list((ROOT / "verifier").glob("*.py"))):
        modn = ".".join(f.relative_to(ROOT).with_suffix("").parts)
        try:
            m = importlib.import_module(modn)
        except Exception:      # noqa: BLE001 - modules needing absent tools are reported by their own tests
            continue
        for n, fn in inspect.getmembers(m, inspect.isfunction):
            if n.startswith("prove_") and fn.__module__ == modn and not any(
                    p.default is p.empty for p in inspect.signature(fn).parameters.values()
                    if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)):
                yield f"{modn}.{n}", fn
    from fractions import Fraction
    from runtime import numeric_bounds as nb
    from runtime import numeric_characterization as ch
    rhos = {}
    host = ch.load("expf_rel")
    if host:
        rhos["host"] = Fraction(float(host["max_rel_error"]))
    for triple in ("aarch64-linux-gnu", "riscv64-linux-gnu"):
        t = ch.load_target("expf_rel", triple)
        if t:
            rhos[triple] = Fraction(float(t["max_rel_error"]))
    for n in (2, 18, 130):
        for who, rho in rhos.items():
            yield (f"runtime.numeric_bounds.z3_check_softmax_factor({n}, rho[{who}])",
                   lambda n=n, rho=rho: nb.z3_check_softmax_factor(n, rho))
        yield f"runtime.numeric_bounds.z3_check_rmsnorm_factor({n})", lambda n=n: nb.z3_check_rmsnorm_factor(n)


def sweep():
    rows = []
    for name, fn in targets():
        t = time.time()
        with sv.capture() as recs:
            try:
                fn()
                err = None
            except Exception as e:   # noqa: BLE001
                err = f"{type(e).__name__}:{str(e)[:120]}"
        vals = sv.validate(recs)
        if "--cvc5" in sys.argv:                                  # C-17: independent solver
            for v, r in zip(vals, recs):
                c = sv.cross_check(r)
                v["cross"] = {k: c[k] for k in ("status", "cvc5") if k in c}
        rows.append({"target": name, "error": err, "queries": len(recs), "seconds": round(time.time() - t, 2),
                     "results": [{k: v for k, v in x.items()} for x in vals]})
    summary = Counter(v["status"] for r in rows for v in r["results"])
    summary.update("cvc5:" + v["cross"]["status"] for r in rows for v in r["results"] if "cross" in v)
    return {"targets": len(rows), "queries": sum(r["queries"] for r in rows), "summary": dict(summary), "rows": rows}


if __name__ == "__main__":
    rep = sweep()
    Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("targets", "queries", "summary")}))
