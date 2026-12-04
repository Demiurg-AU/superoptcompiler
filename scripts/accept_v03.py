import ast
import ctypes
import hashlib
import json
import pathlib
import random
import re
import subprocess
import tempfile

from superopt import parse, emit_llvm, cost
from optimizer.affine import superoptimize
from optimizer.egraph import optimize_egraph
from verifier.ir_verify import verify_ir

MASK = (1 << 64) - 1

CASES = [
    "x*x+x*3",
    "x*x+x*3+x*5",
    "(x*x)-(x*3)",
    "x&(x|7)",
    "x|(x&255)",
    "(x^17)^17",
    "(x+123)-123",
    "(x&17)|(x&32)",
    "(x*x)+(x*(x+1))",
    "(x*x)+(x*17)+(x*31)",
    "(x^255)^(x^127)",
    "((x&15)|(x&240))^0",
]

def run(args):
    return subprocess.run(
        args,
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    ).stdout

def evaluate(n, x):
    if n[0] == "var":
        return x

    if n[0] == "const":
        return n[1]

    a = evaluate(n[1], x)
    b = evaluate(n[2], x)

    return {
        "add": lambda: a + b,
        "sub": lambda: a - b,
        "mul": lambda: a * b,
        "and": lambda: a & b,
        "or": lambda: a | b,
        "xor": lambda: a ^ b,
    }[n[0]]() & MASK

def compile_native(ir, path):
    ll = path.with_suffix(".ll")
    so = path.with_suffix(".so")
    opt = path.with_suffix(".opt.ll")

    ll.write_text(ir)

    run([
        "opt-22", "-passes=verify",
        "-disable-output", str(ll),
    ])

    run([
        "opt-22", "-passes=default<O3>",
        "-S", str(ll), "-o", str(opt),
    ])

    run([
        "clang-22", "-O3",
        "-shared", "-fPIC",
        str(ll), "-o", str(so),
    ])

    lib = ctypes.CDLL(str(so.resolve()))
    fn = lib.superopt
    fn.argtypes = [ctypes.c_uint64]
    fn.restype = ctypes.c_uint64

    operations = sum(
        bool(re.match(r"\s*%[\w.]+ =", line))
        for line in opt.read_text().splitlines()
    )

    return fn, operations

root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v03-", dir="evidence"
    )
)

rng = random.Random(20261204)

inputs = [
    0, 1, 2, 255, 256,
    1 << 63, MASK,
]

inputs += [
    rng.getrandbits(64)
    for _ in range(10000)
]

report = {
    "version": "0.3",
    "architecture": "standalone",
    "system_solver": run(
        ["/usr/bin/z3", "--version"]
    ).strip(),
    "cases": [],
    "wins_vs_llvm_O3_ir": 0,
    "ties_vs_llvm_O3_ir": 0,
    "losses_vs_llvm_O3_ir": 0,
    "wins_vs_v02_ast": 0,
}

for i, expression in enumerate(CASES):
    directory = root / f"case-{i:02d}"
    directory.mkdir()

    source = parse(
        ast.parse(expression, mode="eval")
    )

    old = superoptimize(source)

    candidate, trace = optimize_egraph(source)

    if not any("engine" in e for e in trace):
        raise RuntimeError("No E-Graph execution witness")

    a = emit_llvm(source)
    b = emit_llvm(candidate)

    proof = verify_ir(a, b)

    if proof["verdict"] != "PASS":
        raise RuntimeError(
            f"Verification failed: {expression}"
        )

    (directory / "proof.json").write_text(
        json.dumps(proof, indent=2)
    )

    (directory / "search.json").write_text(
        json.dumps(trace, indent=2)
    )

    f1, c1 = compile_native(
        a, directory / "baseline"
    )

    f2, c2 = compile_native(
        b, directory / "candidate"
    )

    for x in inputs:
        expected = evaluate(source, x)

        if not f1(x) == f2(x) == expected:
            raise RuntimeError(
                f"Native mismatch: {expression}, {x}"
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

    if cost(candidate) < cost(old):
        report["wins_vs_v02_ast"] += 1

    case = {
        "expression": expression,
        "source_cost": cost(source),
        "v02_cost": cost(old),
        "v03_cost": cost(candidate),
        "llvm_O3_ir": c1,
        "superopt_O3_ir": c2,
        "comparison": comparison,
        "verification": "PASS",
        "native_inputs": len(inputs),
    }

    report["cases"].append(case)
    print(json.dumps(case))

report["native_inputs_total"] = (
    len(inputs) * len(CASES)
)

report["performance_claim"] = "NOT_PROVEN"
report["verdict"] = "PASS_CORE_V03_CORRECTNESS"

(root / "report.json").write_text(
    json.dumps(report, indent=2)
)

manifest = []

for file in sorted(root.rglob("*")):
    if file.is_file():
        digest = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()

        manifest.append(
            f"{digest}  {file.relative_to(root)}"
        )

(root / "SHA256SUMS").write_text(
    "\n".join(manifest) + "\n"
)

run([
    "bash", "-c",
    'cd "$1" && sha256sum -c SHA256SUMS',
    "_", str(root),
])

print("\n=== SUPEROPT V0.3 FINAL ===")
print(json.dumps(report, indent=2))
print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:", root)
