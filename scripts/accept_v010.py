import ctypes
import hashlib
import json
import os
import pathlib
import random
import subprocess

from superopt import (
    cost,
    verify,
    emit_llvm,
)

from optimizer.cegis import evaluate

from optimizer.machine import machine_optimize

from verifier.ir_verify import verify_ir

from frontend.mlir_frontend import (
    parse_expression,
    lower_mlir,
    verify_lowering,
    verify_bidirectional,
    compile_native,
)

root = pathlib.Path(os.environ["EVIDENCE"])

previous = pathlib.Path(
    "evidence/core-v096-BScdwlPs"
)

baseline = json.loads(
    (previous/"report.json").read_text()
)

assert baseline["verdict"] == \
    "PASS_CORE_V096_ALIVE2"

CASES = [
    "x",
    "x+0",
    "(x+3)*(x+3)",
    "(x+255)-(x^255)",
    "(x+65535)-(x^65535)",
    "(x^255)+2*(x&255)",
    "2*(x|255)-(x^255)",
    "(x^987654321)+2*(x&987654321)",
    "(x*x)+(x*3)",
    "(x&15)+(x&240)",
    "(x|123456789)-(x&123456789)",
    "x*18446744073709551615+x",
]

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


def load_native(path):

    lib = ctypes.CDLL(
        str(path.resolve())
    )

    fn = lib.superopt

    fn.argtypes = [
        ctypes.c_uint64
    ]

    fn.restype = ctypes.c_uint64

    return fn


def require_pass(result,name):

    if result["verdict"] != "PASS":

        raise RuntimeError(
            name + ": "
            + json.dumps(result)
        )


report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.10",
    "pipeline": [
        "AST",
        "SuperOpt",
        "MLIR Arith/Func",
        "MLIR LLVM Dialect",
        "LLVM IR",
        "Alive2",
        "Native Machine Code",
    ],
    "contract": "defined uint64",
    "cases": [],
    "alive2_translation_checks": 0,
    "native_inputs_total": 0,
    "native_calls_total": 0,
    "global_target_110": "NOT_PROVEN",
}

for index, expression in enumerate(CASES):

    directory = root/f"case-{index:02d}"

    directory.mkdir()

    source = parse_expression(expression)

    candidate, trace = machine_optimize(
        source
    )

    if verify(source,candidate) != "PASS":
        raise RuntimeError("AST_PROOF_FAILED")

    require_pass(
        verify_ir(
            emit_llvm(source),
            emit_llvm(candidate),
        ),
        "INDEPENDENT_IR_PROOF",
    )

    (directory/"optimization.json").write_text(
        json.dumps(trace,indent=2)
    )

    a = lower_mlir(
        source,
        directory/"original",
    )

    b = lower_mlir(
        candidate,
        directory/"candidate",
    )

    proofs = {
        "source_lowering":
            verify_lowering(
                source,a,
                directory/"proof-source",
            ),

        "candidate_lowering":
            verify_lowering(
                candidate,b,
                directory/"proof-candidate",
            ),

        "optimization":
            verify_bidirectional(
                a,b,
                directory/"proof-optimization",
            ),
    }

    for name,result in proofs.items():

        require_pass(result,name)

    (directory/"proofs.json").write_text(
        json.dumps(proofs,indent=2)
    )

    report["alive2_translation_checks"] += 6

    native_a = compile_native(
        directory/"original/lowered.ll",
        directory/"original.so",
    )

    native_b = compile_native(
        directory/"candidate/lowered.ll",
        directory/"candidate.so",
    )

    fn_a = load_native(native_a)
    fn_b = load_native(native_b)

    for x in inputs:

        expected = evaluate(source,x)

        result_a = fn_a(x)
        result_b = fn_b(x)

        if (
            result_a != expected
            or result_b != expected
        ):

            raise RuntimeError(
                f"NATIVE_MISMATCH: "
                f"{expression}, x={x}"
            )

    report["native_inputs_total"] += len(inputs)

    report["native_calls_total"] += (
        2*len(inputs)
    )

    item = {
        "expression": expression,
        "source_cost": cost(source),
        "candidate_cost": cost(candidate),
        "mlir_lowering": "PASS",
        "llvm_verifier": "PASS",
        "alive2_checks": 6,
        "native_inputs": len(inputs),
        "native_verification": "PASS",
    }

    report["cases"].append(item)

    print(
        json.dumps(item),
        flush=True,
    )

assert report["alive2_translation_checks"] == 72

assert report["native_inputs_total"] == 120120

report["verdict"] = (
    "PASS_CORE_V010_MLIR_E2E"
)

(root/"report.json").write_text(
    json.dumps(report,indent=2)
)

manifest = []

for file in sorted(root.rglob("*")):

    if file.is_file() and file.name != "SHA256SUMS":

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

print("\n=== SUPEROPT V0.10 FINAL ===")

print(json.dumps(report,indent=2))

print("EVIDENCE_HASH_CHECK: PASS")

print("EVIDENCE_DIRECTORY:",root)
