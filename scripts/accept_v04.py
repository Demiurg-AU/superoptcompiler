import ast
import ctypes
import hashlib
import json
import pathlib
import random
import re
import subprocess
import tempfile
import time

from superopt import parse, cost, emit_llvm
from optimizer.cegis import synthesize, evaluate
from verifier.ir_verify import verify_ir

CASES = [
    "(x^255)^(x^127)",
    "(x&15)+(x&240)",
    "(x|255)-(x&255)",
    "(x^255)+2*(x&255)",
    "(x+255)-(x^255)",
    "(x|7)^(x&7)",
    "(x&255)|(x&65280)",
    "(x|31)+(x&31)",
    "(x^127)+(x&127)",
    "(x|15)-(x&15)",
    "2*(x|255)-(x^255)",
    "(x*x)+(x*3)",
]

def run(args):
    result = subprocess.run(
        args,
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    return result.stdout


TRIPLE = run([
    "clang-22", "-dumpmachine"
]).strip()


def build(ir, directory, name):

    ll = directory / (name+".ll")
    opt = directory / (name+".opt.ll")
    so = directory / (name+".so")

    ll.write_text(
        f'target triple = "{TRIPLE}"\n\n'
        + ir
    )

    run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        str(ll),
    ])

    run([
        "opt-22",
        "-passes=default<O3>",
        "-S", str(ll),
        "-o", str(opt),
    ])

    run([
        "clang-22",
        "-O3",
        "-shared",
        "-fPIC",
        str(ll),
        "-o", str(so),
    ])

    lib = ctypes.CDLL(
        str(so.resolve())
    )

    fn = lib.superopt
    fn.argtypes = [ctypes.c_uint64]
    fn.restype = ctypes.c_uint64

    operations = sum(
        bool(re.match(
            r"\s*%[\w.]+ =", line
        ))
        for line in opt.read_text().splitlines()
    )

    asm = run([
        "llvm-objdump-22",
        "--disassemble-symbols=superopt",
        str(so),
    ])

    (
        directory / (name+".asm")
    ).write_text(asm)

    return fn, operations, asm


root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v04-",
        dir="evidence",
    )
)

rng = random.Random(20261204)

inputs = [
    0,1,2,3,7,15,
    127,128,255,256,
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
    "version": "0.4",
    "system_z3": run([
        "/usr/bin/z3","--version"
    ]).strip(),
    "wins_vs_llvm_O3_ir": 0,
    "ties_vs_llvm_O3_ir": 0,
    "losses_vs_llvm_O3_ir": 0,
    "wins_vs_v03_ast": 0,
    "cases": [],
    "performance_claim": "NOT_PROVEN",
}

for index, expression in enumerate(CASES):

    directory = root / f"case-{index:02d}"
    directory.mkdir()

    source = parse(
        ast.parse(
            expression,
            mode="eval",
        )
    )

    start = time.monotonic()

    candidate, trace = synthesize(
        source
    )

    elapsed = time.monotonic()-start

    a = emit_llvm(source)
    b = emit_llvm(candidate)

    proof = verify_ir(a,b)

    if proof["verdict"] != "PASS":
        raise RuntimeError(
            "IR verification failed"
        )

    (
        directory / "proof.json"
    ).write_text(
        json.dumps(proof,indent=2)
    )

    (
        directory / "synthesis.json"
    ).write_text(
        json.dumps(trace,indent=2)
    )

    f1,c1,asm1 = build(
        a,directory,"llvm"
    )

    f2,c2,asm2 = build(
        b,directory,"superopt"
    )

    for x in inputs:
        expected = evaluate(source,x)

        if not (
            f1(x) == f2(x) == expected
        ):
            raise RuntimeError(
                f"Mismatch: {expression}, {x}"
            )

    if c2 < c1:
        comparison = "WIN"
        report["wins_vs_llvm_O3_ir"] += 1

    elif c2 == c1:
        comparison = "TIE"
        report["ties_vs_llvm_O3_ir"] += 1

    else:
        comparison = "LOSS"
        report["losses_vs_llvm_O3_ir"] += 1

    if cost(candidate) < trace["baseline_cost"]:
        report["wins_vs_v03_ast"] += 1

    item = {
        "expression": expression,
        "source_cost": cost(source),
        "v03_cost": trace["baseline_cost"],
        "v04_cost": cost(candidate),
        "llvm_O3_ir": c1,
        "superopt_O3_ir": c2,
        "comparison": comparison,
        "generated_candidates": trace["generated"],
        "solver_checks": trace["solver_checks"],
        "counterexamples": len(
            trace["counterexamples"]
        ),
        "accepted_candidates": len(
            trace["accepted"]
        ),
        "search_seconds": round(elapsed,6),
        "stop_reason": trace["stop_reason"],
        "native_inputs": len(inputs),
        "verification": "PASS",
    }

    report["cases"].append(item)

    print(
        json.dumps(item),
        flush=True,
    )

report["native_inputs_total"] = (
    len(inputs)*len(CASES)
)

report["generated_candidates_total"] = sum(
    c["generated_candidates"]
    for c in report["cases"]
)

report["counterexamples_total"] = sum(
    c["counterexamples"]
    for c in report["cases"]
)

report["verdict"] = (
    "PASS_CORE_V04_CORRECTNESS"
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

run([
    "bash","-c",
    'cd "$1" && sha256sum -c SHA256SUMS',
    "_",str(root),
])

print("\n=== SUPEROPT V0.4 FINAL ===")
print(json.dumps(report,indent=2))
print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:",root)
