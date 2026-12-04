import ast
import ctypes
import hashlib
import json
import pathlib
import random
import subprocess
import tempfile

from superopt import (
    parse, emit_llvm, cost
)

from optimizer.cegis import evaluate

from optimizer.machine import (
    machine_optimize, rank
)

from verifier.ir_verify import verify_ir

CASES = [
    "(x+255)-(x^255)",
    "(x+65535)-(x^65535)",
    "(x*3999196469104984066)&511",
    "(x*4107592926735892482)&131071",
    "(x^255)+2*(x&255)",
    "2*(x|255)-(x^255)",
    "(x^987654321)+2*(x&987654321)",
    "(x*x)+(x*3)",
    "(x&15)+(x&240)",
    "(x|123456789)-(x&123456789)",
]

root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v08-",
        dir="evidence",
    )
)

rng = random.Random(20261204)

inputs = [
    0,1,2,255,256,
    511,512,65535,
    1 << 63,
    (1 << 64)-1,
]

inputs.extend(
    rng.getrandbits(64)
    for _ in range(10000)
)

report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.8",
    "model": "LLVM MCA / Tiger Lake",
    "cases": [],
    "model_wins": 0,
    "model_ties": 0,
    "model_losses": 0,
    "performance_claim":
        "MODEL_ESTIMATE_ONLY",
}

for index, text in enumerate(CASES):

    directory = root / f"case-{index:02d}"
    directory.mkdir()

    source = parse(
        ast.parse(text, mode="eval")
    )

    candidate, trace = (
        machine_optimize(source)
    )

    proof = verify_ir(
        emit_llvm(source),
        emit_llvm(candidate)
    )

    if proof["verdict"] != "PASS":
        raise RuntimeError(
            "IR_VERIFICATION_FAILED"
        )

    (directory/"proof.json").write_text(
        json.dumps(proof,indent=2)
    )

    (directory/"trace.json").write_text(
        json.dumps(trace,indent=2)
    )

    ll = directory/"candidate.ll"
    so = directory/"candidate.so"

    ll.write_text(
        'target triple = '
        '"x86_64-pc-linux-gnu"\n\n'
        + emit_llvm(candidate)
    )

    subprocess.run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        str(ll),
    ],check=True,timeout=30)

    subprocess.run([
        "clang-22",
        "-O3",
        "-march=tigerlake",
        "-shared",
        "-fPIC",
        str(ll),
        "-o",
        str(so),
    ],check=True,timeout=30)

    library = ctypes.CDLL(
        str(so.resolve())
    )

    fn = library.superopt
    fn.argtypes = [ctypes.c_uint64]
    fn.restype = ctypes.c_uint64

    for x in inputs:

        if fn(x) != evaluate(source,x):
            raise RuntimeError(
                f"NATIVE_MISMATCH: {x}"
            )

    before = trace["baseline"]
    after = trace["selected"]

    if rank(after) < rank(before):
        comparison = "WIN"
        report["model_wins"] += 1

    elif rank(after) > rank(before):
        comparison = "LOSS"
        report["model_losses"] += 1

    else:
        comparison = "TIE"
        report["model_ties"] += 1

    item = {
        "expression": text,
        "candidate": candidate,
        "source_ast_operations":
            cost(source),
        "selected_ast_operations":
            cost(candidate),
        "baseline_machine": before,
        "selected_machine": after,
        "comparison": comparison,
        "native_inputs": len(inputs),
        "verification": "PASS",
    }

    report["cases"].append(item)

    print(
        json.dumps(item,indent=2),
        flush=True,
    )

report["native_inputs_total"] = (
    len(inputs)*len(CASES)
)

if report["model_losses"]:
    raise RuntimeError(
        "MODEL_REGRESSION"
    )

report["verdict"] = (
    "PASS_CORE_V08_CORRECTNESS"
)

report["target_110"] = "NOT_PROVEN"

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

print("\n=== SUPEROPT V0.8 FINAL ===")
print(json.dumps(report,indent=2))
print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:",root)
