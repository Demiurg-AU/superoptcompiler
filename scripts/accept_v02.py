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
from verifier.ir_verify import verify_ir

MASK = (1 << 64) - 1

cases = [
    "x*3+x*5",
    "x*7-x*6",
    "x+x+x+x",
    "(x+10)-(x+3)",
    "((x*3)+(x*5))^0",
    "x*18446744073709551615+x",
    "(x*x)+(x*3)+(x*5)",
]

def command(args):
    return subprocess.run(
        args,
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    ).stdout

def count_ir(text):
    return sum(
        bool(re.match(r"\s*%[\w.]+ =", line))
        for line in text.splitlines()
    )

def load_native(path):
    library = ctypes.CDLL(str(path.resolve()))
    fn = library.superopt
    fn.argtypes = [ctypes.c_uint64]
    fn.restype = ctypes.c_uint64
    return fn

def reference(node, x):
    op = node[0]

    if op == "var":
        return x

    if op == "const":
        return node[1]

    a = reference(node[1], x)
    b = reference(node[2], x)

    return {
        "add": lambda: a+b,
        "sub": lambda: a-b,
        "mul": lambda: a*b,
        "and": lambda: a&b,
        "or": lambda: a|b,
        "xor": lambda: a^b,
    }[op]() & MASK

root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v02-",
        dir="evidence",
    )
)

triple = command([
    "clang-22", "-dumpmachine"
]).strip()

report = {
    "project": "SuperOptCompiler",
    "version": "0.2",
    "architecture": "standalone",
    "target": triple,
    "solver": command(["/usr/bin/z3", "--version"]).strip(),
    "cases": [],
    "performance_claim": "NOT_PROVEN",
}

rng = random.Random(20261204)

inputs = [
    0, 1, 2,
    (1 << 63)-1,
    1 << 63,
    MASK,
]

inputs += [
    rng.getrandbits(64)
    for _ in range(10000)
]

for index, expression in enumerate(cases):
    directory = root / f"case-{index:02d}"
    directory.mkdir()

    source = parse(
        ast.parse(expression, mode="eval")
    )

    candidate = superoptimize(source)

    a = emit_llvm(source)
    b = emit_llvm(candidate)

    witness = verify_ir(a, b)

    (directory / "verification.json").write_text(
        json.dumps(witness, indent=2)
    )

    if witness["verdict"] != "PASS":
        raise RuntimeError(
            f"IR verification failed: {expression}"
        )

    for name, ir in [
        ("original", a),
        ("candidate", b),
    ]:
        path = directory / f"{name}.ll"

        path.write_text(
            f'target triple = "{triple}"\n\n' + ir
        )

        command([
            "opt-22",
            "-passes=verify",
            "-disable-output",
            str(path),
        ])

        command([
            "opt-22",
            "-passes=default<O3>",
            "-S",
            str(path),
            "-o",
            str(directory / f"{name}-O3.ll"),
        ])

        command([
            "clang-22",
            "-O3",
            "-shared",
            "-fPIC",
            str(path),
            "-o",
            str(directory / f"{name}.so"),
        ])

    original = load_native(
        directory / "original.so"
    )

    optimized = load_native(
        directory / "candidate.so"
    )

    for x in inputs:
        expected = reference(source, x)

        if not (
            original(x) == optimized(x) == expected
        ):
            raise RuntimeError(
                f"Native mismatch: {expression}, x={x}"
            )

    item = {
        "expression": expression,
        "source_operations": cost(source),
        "superopt_operations": cost(candidate),
        "llvm_O3_operations": count_ir(
            (directory / "original-O3.ll").read_text()
        ),
        "superopt_then_O3_operations": count_ir(
            (directory / "candidate-O3.ll").read_text()
        ),
        "independent_ir_verification": "PASS",
        "native_inputs_verified": len(inputs),
    }

    report["cases"].append(item)
    print(json.dumps(item))

report["total_native_inputs"] = (
    len(inputs) * len(cases)
)

report["verdict"] = "PASS_CORE_V02"

(root / "report.json").write_text(
    json.dumps(report, indent=2)
)

manifest = []

for path in sorted(root.rglob("*")):
    if path.is_file():
        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        manifest.append(
            f"{digest}  {path.relative_to(root)}"
        )

(root / "SHA256SUMS").write_text(
    "\n".join(manifest) + "\n"
)

print("\n=== FINAL REPORT ===")
print(json.dumps(report, indent=2))
print(f"EVIDENCE_DIRECTORY: {root}")

command([
    "bash", "-c",
    'cd "$1" && sha256sum -c SHA256SUMS',
    "_", str(root),
])

print("EVIDENCE_HASH_CHECK: PASS")
