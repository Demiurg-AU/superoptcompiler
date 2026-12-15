"""C-17: one SMT-LIB2 query in cvc5, in its own process. stdin JSON {"smt2", "extra", "proofs"}; stdout JSON."""
import hashlib
import json
import sys


def main():
    req = json.loads(sys.stdin.read())
    import cvc5
    text = req["smt2"]
    if "(set-logic" not in text:
        text = "(set-logic ALL)\n" + text
    if req.get("extra"):
        k = text.rfind("(check-sat)")
        text = text[:k] + "\n".join(req["extra"]) + "\n" + text[k:]
    tm = cvc5.TermManager()
    s = cvc5.Solver(tm)
    s.setOption("produce-models", "true")
    if req.get("proofs"):
        s.setOption("produce-proofs", "true")
        s.setOption("check-proofs", "true")
    p = cvc5.InputParser(s)
    p.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, text, "query")
    sm = p.getSymbolManager()
    status, n_before = None, None
    while True:
        c = p.nextCommand()
        if c.isNull():
            break
        cs = str(c)
        if cs.startswith("(check-sat"):
            n_before = len(s.getAssertions())
            r = s.checkSat()
            status = "sat" if r.isSat() else "unsat" if r.isUnsat() else "unknown"
            break
        c.invoke(s, sm)
    out = {"status": status, "assertions": n_before, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "cvc5": cvc5.__version__ if hasattr(cvc5, "__version__") else "cvc5"}
    if status == "unsat" and req.get("proofs"):
        try:
            pf = s.getProof()
            parts = [s.proofToString(x) for x in pf]
            body = "\n".join(x.decode() if isinstance(x, bytes) else str(x) for x in parts)
            out.update(proof_sha256=hashlib.sha256(body.encode()).hexdigest(), cvc5_internal_proof_check="PASS")
        except Exception as e:      # noqa: BLE001
            out.update(cvc5_internal_proof_check=f"FAIL:{type(e).__name__}:{str(e)[:120]}")
    if status == "sat":
        out["model_terms"] = len(sm.getDeclaredTerms())
    print(json.dumps(out))


if __name__ == "__main__":
    main()
