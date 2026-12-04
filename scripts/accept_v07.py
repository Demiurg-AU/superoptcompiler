import ast
import ctypes
import hashlib
import json
import pathlib
import random
import subprocess
import tempfile
import time

from superopt import parse, cost, emit_llvm
from optimizer.cegis import synthesize, evaluate
from optimizer.parametric import (
    synthesize_parameters,
)
from verifier.ir_verify import verify_ir

CASES = [
    "(x+255)-(x^255)",
    "(x^12345)+2*(x&12345)",
    "(x^987654321)+2*(x&987654321)",
    "(x|98765)+(x&98765)",
    "(x^12345)^(x^98765)",
    "(x^255)+2*(x&255)",
    "2*(x|255)-(x^255)",
    "(x|123456789)-(x&123456789)",
    "(x+65535)-(x^65535)",
    "(x*x)+(x*3)",
]

root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v07-",
        dir="evidence",
    )
)

rng = random.Random(20261204)

inputs = [
    0,1,2,255,256,
    65535,1 << 63,
    (1 << 64)-1,
]

inputs.extend(
    rng.getrandbits(64)
    for _ in range(10000)
)

report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.7",
    "cases": [],
    "wins_vs_v04": 0,
    "losses_vs_v04": 0,
    "ties_vs_v04": 0,
    "counterexamples_total": 0,
    "target_110": "NOT_PROVEN",
}

def run(args):
    return subprocess.run(
        [str(x) for x in args],
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    ).stdout

for index, text in enumerate(CASES):

    directory = root / f"case-{index:02d}"
    directory.mkdir()

    source = parse(
        ast.parse(text, mode="eval")
    )

    start = time.monotonic()

    old, old_trace = synthesize(source)

    old_seconds = time.monotonic()-start

    start = time.monotonic()

    new, trace = synthesize_parameters(
        source
    )

    new_seconds = time.monotonic()-start

    # Preserve the best proven result.
    candidate = (
        new if cost(new) < cost(old)
        else old
    )

    if cost(new) < cost(old):
        comparison = "WIN"
        report["wins_vs_v04"] += 1

    elif cost(new) > cost(old):
        comparison = "LOSS"
        report["losses_vs_v04"] += 1

    else:
        comparison = "TIE"
        report["ties_vs_v04"] += 1

    proof = verify_ir(
        emit_llvm(source),
        emit_llvm(candidate),
    )

    if proof["verdict"] != "PASS":
        raise RuntimeError(
            "VERIFICATION_FAILED"
        )

    (directory/"proof.json").write_text(
        json.dumps(proof, indent=2)
    )

    (directory/"search.json").write_text(
        json.dumps(trace, indent=2)
    )

    ll = directory/"candidate.ll"
    so = directory/"candidate.so"

    ll.write_text(emit_llvm(candidate))

    run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        ll,
    ])

    run([
        "clang-22",
        "-O3",
        "-shared",
        "-fPIC",
        ll,
        "-o",
        so,
    ])

    lib = ctypes.CDLL(
        str(so.resolve())
    )

    fn = lib.superopt
    fn.argtypes = [ctypes.c_uint64]
    fn.restype = ctypes.c_uint64

    for x in inputs:
        if fn(x) != evaluate(source,x):
            raise RuntimeError(
                f"NATIVE_MISMATCH: {x}"
            )

    item = {
        "expression": text,
        "source_cost": cost(source),
        "v04_cost": cost(old),
        "parametric_cost": cost(new),
        "selected_cost": cost(candidate),
        "comparison": comparison,
        "v04_generated":
            old_trace["generated"],
        "v04_seconds": old_seconds,
        "parametric_seconds": new_seconds,
        "templates_checked":
            trace["templates_checked"],
        "solver_calls":
            trace["solver_calls"],
        "counterexamples":
            len(trace["counterexamples"]),
        "accepted":
            trace["accepted"],
        "native_inputs": len(inputs),
        "verification": "PASS",
    }

    report["counterexamples_total"] += (
        item["counterexamples"]
    )

    report["cases"].append(item)

    print(
        json.dumps(item,indent=2),
        flush=True,
    )

report["native_inputs_total"] = (
    len(inputs)*len(CASES)
)

report["verdict"] = (
    "PASS_CORE_V07_CORRECTNESS"
)

report["parametric_improvement"] = (
    "PASS"
    if report["wins_vs_v04"] > 0
    else "NOT_PROVEN"
)

(root/"report.json").write_text(
    json.dumps(report,indent=2)
)

manifest = []

for file in sorted(root.rglob("*")):
    if file.is_file():
        digest = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()

        manifest.append(
            f"{digest}  "
            f"{file.relative_to(root)}"
        )

(root/"SHA256SUMS").write_text(
    "\n".join(manifest)+"\n"
)

subprocess.run(
    ["sha256sum","-c","SHA256SUMS"],
    cwd=root,
    check=True,
    stdout=subprocess.DEVNULL,
)

print("\n=== SUPEROPT V0.7 FINAL ===")
print(json.dumps(report,indent=2))
print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:",root)
