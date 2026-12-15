"""v1.4.0: Independent Proof-Carrying Certificate Verifier (SMT-LIB2 proof object + isolated solver check)."""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import pathlib
import z3

def build_smt2_proof_object(solver: z3.Solver, theorem_name: str, logic: str = "QF_NRA") -> dict:
    """Export a self-contained, reproducible SMT-LIB2 script from a Z3 solver before check()."""
    smt2_script = f"(set-logic {logic})\n" + solver.to_smt2()
    if "(check-sat)" not in smt2_script:
        smt2_script += "\n(check-sat)\n"
    smt2_sha = hashlib.sha256(smt2_script.encode("utf-8")).hexdigest()
    return {
        "theorem_name": theorem_name,
        "logic": logic,
        "smt2_sha256": smt2_sha,
        "smt2_script": smt2_script,
        "z3_version": z3.get_version_string(),
    }

def verify_smt2_proof_independently(proof_obj: dict) -> dict:
    """Independently verify an exported SMT2 proof object in an isolated process (cvc5 if installed, plus isolated Z3 subprocess)."""
    script = proof_obj.get("smt2_script", "")
    expected_sha = proof_obj.get("smt2_sha256", "")
    if not script or "(check-sat)" not in script:
        raise ValueError("INVALID_SMT2_PROOF_OBJECT")
    actual_sha = hashlib.sha256(script.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("SMT2_PROOF_SHA256_MISMATCH")

    # Balanced S-expression structural validation
    depth = 0
    for ch in script:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("MALFORMED_SMT2_SEXPR")
    if depth != 0:
        raise ValueError("UNBALANCED_SMT2_SEXPR")

    verifiers_used = []
    # 1. External cvc5 solver if available on system
    cvc5_bin = shutil.which("cvc5")
    if cvc5_bin:
        with tempfile.TemporaryDirectory(prefix="superopt-cvc5-") as td:
            f = pathlib.Path(td) / "proof.smt2"
            f.write_text(script, encoding="utf-8")
            try:   # C-02: wall clock only as safety net; cvc5 resource limits not verified here (no cvc5 in this contour)
                p = subprocess.run([cvc5_bin, str(f)], capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                raise RuntimeError("CVC5_TIMEOUT: wall-clock safety limit (environment, not a verdict)")
            out = p.stdout.strip().splitlines()
            if not out or out[-1].strip() != "unsat":
                raise RuntimeError(f"CVC5_VERIFICATION_FAILED: {p.stdout} {p.stderr}")
            verifiers_used.append("cvc5")

    # 2. Isolated fresh Python+Z3 process (zero shared state with compiler)
    # C-02: deterministic resource limit (rlimit) and fixed seed; wall clock only as a safety net
    from verifier.solver_policy import WALL_SAFETY_MS, isolated_check_code
    try:
        p2 = subprocess.run([sys.executable, "-c", isolated_check_code()], input=script, capture_output=True, text=True,
                            timeout=WALL_SAFETY_MS / 1000)
    except subprocess.TimeoutExpired:
        raise RuntimeError("INDEPENDENT_SMT2_CHECK_TIMEOUT: wall-clock safety limit (environment, not a verdict)")
    first = (p2.stdout.strip().splitlines() or [""])[0]
    if p2.returncode == 3 or first == "sat":
        raise RuntimeError(f"INDEPENDENT_SMT2_CHECK_FAILED: {p2.stdout} {p2.stderr}")
    if p2.returncode != 0 or first != "unsat":
        raise RuntimeError(f"INDEPENDENT_SMT2_CHECK_UNKNOWN: {p2.stdout.strip()} {p2.stderr[-200:]}")
    verifiers_used.append(f"isolated-z3-{z3.get_version_string()}")

    return {
        "verdict": "PASS",
        "theorem_name": proof_obj.get("theorem_name"),
        "smt2_sha256": actual_sha,
        "independent_verifiers": verifiers_used,
        "result": "unsat",
    }
