import ctypes
import hashlib
import itertools
import json
import os
import pathlib
import random

from frontend.multivar import (
    MASK,
    parse_expression,
    evaluate,
    prove,
    emit_llvm,
    lower_mlir,
    verify_bidirectional,
    compile_native,
    tree_cost,
    dag_cost,
    run,
)

from optimizer.multivar import optimize

root = pathlib.Path(os.environ["EVIDENCE"])

P = ("x","y","z")

CASES = [
    "x+y+z",
    "x*y+x*z",
    "x*y-x*z",
    "(x|y)+(x&y)",
    "(x^y)+2*(x&y)",
    "(x|y)-(x&y)",
    "(x+y)*(x+y)",
    "(x+y)*(x+y)+z",
    "(x^y)^y",
    "(x&y)|(x&z)",
    "x*18446744073709551615+x+y",
    "((x|y)+(x&y))*z",
]

rng = random.Random(20261204)

boundaries = [
    0,1,2,255,
    1 << 63,MASK,
]

inputs = list(
    itertools.product(
        boundaries,repeat=3
    )
)

inputs.extend(
    tuple(
        rng.getrandbits(64)
        for _ in P
    )
    for _ in range(10000)
)


def require(result,name):

    if result["verdict"] != "PASS":

        raise RuntimeError(
            name+":"+json.dumps(result)
        )


def native(path):

    lib = ctypes.CDLL(
        str(path.resolve())
    )

    function = lib.superopt

    function.argtypes = [
        ctypes.c_uint64
        for _ in P
    ]

    function.restype = ctypes.c_uint64

    return function


report = {
    "project":"SuperOptCompiler",
    "architecture":"standalone",
    "version":"0.11",
    "parameters":P,
    "semantic_domain":
        "defined uint64, modular arithmetic",
    "cases":[],
    "dag_wins":0,
    "dag_ties":0,
    "dag_losses":0,
    "alive2_checks":0,
    "native_input_tuples":0,
    "native_calls":0,
    "global_target_110":"NOT_PROVEN",
}

for index,text in enumerate(CASES):

    directory = root/f"case-{index:02d}"
    directory.mkdir()

    source = parse_expression(text,P)

    candidate,trace = optimize(source,P)

    require(
        prove(source,candidate,P),
        "SMT_EQUIVALENCE",
    )

    (directory/"optimization.json").write_text(
        json.dumps(trace,indent=2)
    )

    a = lower_mlir(
        source,P,directory/"original"
    )

    b = lower_mlir(
        candidate,P,directory/"candidate"
    )

    proofs = {
        "original_lowering":
            verify_bidirectional(
                emit_llvm(source,P),
                a,
                directory/"proof-original",
            ),

        "candidate_lowering":
            verify_bidirectional(
                emit_llvm(candidate,P),
                b,
                directory/"proof-candidate",
            ),

        "optimization":
            verify_bidirectional(
                a,b,
                directory/"proof-optimization",
            ),
    }

    for name,result in proofs.items():

        require(result,name)

    (directory/"proofs.json").write_text(
        json.dumps(proofs,indent=2)
    )

    original = compile_native(
        directory/"original/lowered.ll",
        directory/"original.so",
    )

    optimized = compile_native(
        directory/"candidate/lowered.ll",
        directory/"candidate.so",
    )

    fn_a = native(original)
    fn_b = native(optimized)

    for values in inputs:

        expected = evaluate(
            source,
            dict(zip(P,values)),
        )

        if (
            fn_a(*values) != expected
            or fn_b(*values) != expected
        ):

            raise RuntimeError(
                f"NATIVE_MISMATCH: {text}, {values}"
            )

    before = dag_cost(source)
    after = dag_cost(candidate)

    comparison = (
        "WIN" if after < before
        else "LOSS" if after > before
        else "TIE"
    )

    report[
        "dag_"+comparison.lower()+"s"
        if comparison != "LOSS"
        else "dag_losses"
    ] += 1

    report["alive2_checks"] += 6

    report["native_input_tuples"] += len(inputs)

    report["native_calls"] += 2*len(inputs)

    item = {
        "expression":text,
        "candidate":candidate,
        "tree_before":tree_cost(source),
        "tree_after":tree_cost(candidate),
        "dag_before":before,
        "dag_after":after,
        "comparison":comparison,
        "alive2":"PASS",
        "native":"PASS",
        "inputs":len(inputs),
    }

    report["cases"].append(item)

    print(
        json.dumps(item),
        flush=True,
    )

if report["dag_losses"]:
    raise RuntimeError("DAG_REGRESSION")

if report["dag_wins"] == 0:
    raise RuntimeError("NO_DAG_IMPROVEMENT")

assert report["alive2_checks"] == 72

assert report["native_input_tuples"] == 122592

assert report["native_calls"] == 245184

report["verdict"] = (
    "PASS_CORE_V011_MULTIVAR_DAG"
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

run([
    "bash","-c",
    'cd "$1" && sha256sum -c SHA256SUMS',
    "_",root,
])

print("\n=== SUPEROPT V0.11 FINAL ===")

print(json.dumps(report,indent=2))

print("EVIDENCE_HASH_CHECK: PASS")

print("EVIDENCE_DIRECTORY:",root)
