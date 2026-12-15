"""C-25: merge the open-obligation register, the single-query reruns of its ERROR rows and the external (ethos) check
into the evidence files. Never upgrades an open status: a row becomes UNSAT_* only from a cvc5 'unsat' verdict that
agrees with z3; MEMOUT/TIMEOUT/ERROR/UNKNOWN stay open.

    python3 scripts/portability/smt_c25_finalize.py REGISTER RERUN_PROOFS RERUN_NOPROOF EXTERNAL OUTDIR"""
import json
import sys
from collections import Counter
from pathlib import Path

OPEN = {"TIMEOUT", "UNKNOWN", "ERROR", "MEMOUT", "UNSUPPORTED", "NOT_TESTED"}


def main(reg_p, rp_p, rn_p, ext_p, out):
    reg = json.loads(Path(reg_p).read_text())
    rp, rn = json.loads(Path(rp_p).read_text()), json.loads(Path(rn_p).read_text())
    ext = json.loads(Path(ext_p).read_text())
    for k, r in reg["rows"].items():
        if k in rp:
            r["reruns"] = [{"proofs": True, **rp[k]}, {"proofs": False, **rn[k]}]
            last = rn[k]["status"]
            r["cvc5_final"] = {"status": last, "proofs": False, "memory_limit_bytes": rn[k]["memory_limit_bytes"]}
            if last == "unsat" and r["z3"] == "unsat":
                r["status"] = ("UNSAT_CROSS_SOLVER_VIA_TRANSLATION" if "translation" in r else "UNSAT_CROSS_SOLVER")
            else:
                r["status"] = last.upper()
        else:
            r["cvc5_final"] = {"status": r["cvc5"]["status"], "proofs": True}
        e = ext["rows"].get(k)
        if e:
            r["external_proof_check"] = e["external"]
        elif r["status"].startswith("UNSAT_") and k in rp:
            r["external_proof_check"] = "NOT_TESTED"
            r["external_not_tested_reason"] = "CVC5_MEMOUT_WHILE_PRODUCING_PROOF (3 GiB)"
        else:
            r["external_proof_check"] = "NOT_TESTED"
            r["external_not_tested_reason"] = "NO_UNSAT_VERDICT"
    reg["summary"] = dict(Counter(r["status"] for r in reg["rows"].values()))
    reg["external_summary"] = dict(Counter(r["external_proof_check"] for r in reg["rows"].values()))
    out = Path(out)
    (out / "open-register.json").write_text(json.dumps(reg, indent=1))
    (out / "external-check.json").write_text(json.dumps(ext, indent=1))
    return reg


if __name__ == "__main__":
    r = main(*sys.argv[1:6])
    print(json.dumps({"summary": r["summary"], "external": r["external_summary"]}))
