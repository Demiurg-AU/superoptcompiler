import ast
import ctypes
import hashlib
import itertools
import json
import os
import pathlib
import random
import subprocess
import time
import traceback

from runtime.compiler import compile_program

from frontend.multivar import (
    parse_expression,
    prove,
)

from verifier.alive_gate import verify_alive

ROOT = pathlib.Path.cwd()

EVIDENCE = pathlib.Path(
    os.environ["EVIDENCE"]
)

MASK = (1 << 64)-1

PARAMETERS = ("x","y","z")

SEED = 20261204

PROGRAMS = 32

INPUTS_PER_PROGRAM = 31250

rng = random.Random(SEED)

# Separate acceptance corpus.
# These are not used to modify rewrite rules.

FIXED = [
    "((x+y)-z)+z",
    "(x*y)+(y*z)",
    "(x*y)-(y*z)",
    "(x^z)^x",
    "(x&y)|(z&y)",
    "(x|z)&(y|z)",
    "((x+y)*(x+y))-(x+y)",
    "(x-y)+(y-z)",
    "(x|y)^(x&y)",
    "((x^y)^z)^y",
    "(x*17)+(x*31)",
    "(x&65535)|(x&16711680)",
    "(x+y)*(z+1)",
    "((x*y)+z)-(x*y)",
    "(x|255)+(x&255)",
    "((x+1)*(y+1))-(x*y)",
]

OPERATIONS = [
    "+","-","*","&","|","^"
]

CONSTANTS = [
    "0","1","2","3","7",
    "15","31","127","255",
    "65535",
]

LEAVES = list(PARAMETERS)+CONSTANTS


def generate_expression(depth):

    if depth <= 0 or rng.random() < 0.30:
        return rng.choice(LEAVES)

    op = rng.choice(OPERATIONS)

    left = generate_expression(depth-1)

    right = generate_expression(depth-1)

    return f"({left}{op}{right})"


generated = []

seen = set(FIXED)

while len(generated) < 16:

    expression = generate_expression(3)

    syntax = ast.parse(
        expression,mode="eval"
    )

    variables = {
        node.id
        for node in ast.walk(syntax)
        if isinstance(node,ast.Name)
    }

    if (
        expression not in seen
        and variables
        and isinstance(syntax.body,ast.BinOp)
    ):

        generated.append(expression)
        seen.add(expression)

CASES = FIXED+generated

assert len(CASES) == PROGRAMS

(EVIDENCE/"corpus.json").write_text(
    json.dumps({
        "seed":SEED,
        "fixed":FIXED,
        "generated":generated,
    },indent=2)+"\n"
)

# Independent oracle.
# It does not import the compiler's evaluate(),
# optimizer, or symbolic arithmetic implementation.
#
# Python integers are arbitrary precision.
# For +,-,*,&,|,^ the final reduction modulo
# 2^64 agrees with unsigned modular arithmetic.

def make_oracle(expression):

    code = compile(
        expression,
        "<acceptance-oracle>",
        "eval",
    )

    def oracle(x,y,z):

        return eval(
            code,
            {"__builtins__":{}},
            {"x":x,"y":y,"z":z},
        ) & MASK

    return oracle


EDGES = [
    0,
    1,
    2,
    7,
    255,
    256,
    65535,
    (1 << 31)-1,
    1 << 31,
    (1 << 32)-1,
    1 << 32,
    (1 << 63)-1,
    1 << 63,
    MASK-1,
    MASK,
]

BOUNDARIES = list(
    itertools.product(
        EDGES,repeat=3
    )
)

assert len(BOUNDARIES) == 3375


def input_stream(case_id):

    yield from BOUNDARIES

    generator = random.Random(
        SEED+case_id+1
    )

    remaining = (
        INPUTS_PER_PROGRAM
        - len(BOUNDARIES)
    )

    for _ in range(remaining):

        yield tuple(
            generator.getrandbits(64)
            for _ in range(3)
        )


def native_function(path):

    library = ctypes.CDLL(
        str(pathlib.Path(path).resolve())
    )

    function = library.superopt

    function.argtypes = [
        ctypes.c_uint64
    ]*3

    function.restype = (
        ctypes.c_uint64
    )

    return library,function


def sha(path):

    return hashlib.sha256(
        pathlib.Path(path).read_bytes()
    ).hexdigest()


report = {
    "project":"SuperOptCompiler",
    "version":"0.15",
    "architecture":"standalone",
    "source_commit":subprocess.check_output(
        ["git","rev-parse","HEAD"],
        text=True,
    ).strip(),
    "seed":SEED,
    "programs_planned":PROGRAMS,
    "inputs_per_program":INPUTS_PER_PROGRAM,
    "programs_passed":0,
    "native_input_trials":0,
    "native_calls":0,
    "mismatches":0,
    "compilation_failures":0,
    "optimized_programs":0,
    "baseline_programs":0,
    "cases":[],
    "canaries":[],
    "global_target_110":"NOT_PROVEN",
    "external_benchmarks":"OPEN",
    "full_memory_formal_proof":"OPEN",
    "production_release":"HOLD",
}


def save_report():

    (EVIDENCE/"report.json").write_text(
        json.dumps(
            report,indent=2
        )+"\n"
    )


print("=== NEGATIVE CANARIES ===")

negative_pairs = [
    ("x+y","x"),
    ("x*y","x+y"),
    ("x^y","x|y"),
    ("x+z","x+y"),
    ("x-1","x+1"),
    ("x&255","x"),
]

for source,target in negative_pairs:

    result = prove(
        parse_expression(
            source,PARAMETERS
        ),
        parse_expression(
            target,PARAMETERS
        ),
        PARAMETERS,
    )

    matched = (
        result["verdict"] == "FAIL"
    )

    counterexample_valid = False

    if matched:

        values = result["counterexample"]

        inputs = tuple(
            values[name]
            for name in PARAMETERS
        )

        counterexample_valid = (
            make_oracle(source)(*inputs)
            != make_oracle(target)(*inputs)
        )

    item = {
        "source":source,
        "target":target,
        "proof":result,
        "counterexample_valid":
            counterexample_valid,
        "matched":
            matched and counterexample_valid,
    }

    report["canaries"].append(item)

    print(
        json.dumps(item),
        flush=True,
    )


# Additional Alive2 canary using independently
# written LLVM IR.

TRIPLE = (
    'target triple = '
    '"x86_64-pc-linux-gnu"'
)

source_ir = f'''{TRIPLE}

define i64 @superopt(i64 noundef %x) {{
entry:
  %r = add i64 %x, 1
  ret i64 %r
}}
'''

wrong_ir = f'''{TRIPLE}

define i64 @superopt(i64 noundef %x) {{
entry:
  %r = add i64 %x, 2
  ret i64 %r
}}
'''

alive_canary = verify_alive(
    source_ir,
    wrong_ir,
    EVIDENCE/"alive2-negative-canary",
)

report["canaries"].append({
    "name":"alive2_negative",
    "proof":alive_canary,
    "matched":
        alive_canary["verdict"] == "FAIL",
})

canaries_pass = all(
    item["matched"]
    for item in report["canaries"]
)

print(
    "NEGATIVE_CANARIES:",
    "PASS" if canaries_pass else "FAIL",
)

save_report()

if not canaries_pass:

    report["verdict"] = "FAIL_CANARY_GATE"

    save_report()

    raise SystemExit(3)


print("=== DIFFERENTIAL NATIVE FUZZING ===")

started = time.perf_counter()

for case_id,expression in enumerate(CASES):

    case_directory = (
        EVIDENCE/f"case-{case_id:02d}"
    )

    item = {
        "id":case_id,
        "expression":expression,
        "origin":(
            "fixed"
            if case_id < len(FIXED)
            else "generated"
        ),
        "checked_inputs":0,
        "verdict":"HOLD",
    }

    try:

        result = compile_program(
            expression,
            PARAMETERS,
            case_directory,
            kind="scalar",
            selection="verified",
        )

        if result["verdict"] != "PASS_CODEGEN":

            raise RuntimeError(
                "CODEGEN_NOT_ACCEPTED"
            )

        if sha(
            result["native_binary"]
        ) != result["native_sha256"]:

            raise RuntimeError(
                "BINARY_INTEGRITY_FAILURE"
            )

        library,function = native_function(
            result["native_binary"]
        )

        oracle = make_oracle(expression)

        item["selection"] = (
            result["selected"]
        )

        item["dag_before"] = (
            result["dag_before"]
        )

        item["dag_after"] = (
            result["dag_after"]
        )

        item["native_sha256"] = (
            result["native_sha256"]
        )

        mismatch = False

        for x,y,z in input_stream(case_id):

            expected = oracle(x,y,z)

            actual = function(x,y,z)

            item["checked_inputs"] += 1

            report["native_input_trials"] += 1

            report["native_calls"] += 1

            if expected != actual:

                witness = {
                    "expression":expression,
                    "inputs":{
                        "x":x,
                        "y":y,
                        "z":z,
                    },
                    "expected":expected,
                    "actual":actual,
                }

                (
                    case_directory/
                    "counterexample.json"
                ).write_text(
                    json.dumps(
                        witness,indent=2
                    )+"\n"
                )

                item["counterexample"] = (
                    witness
                )

                item["verdict"] = (
                    "FAIL_NATIVE_MISMATCH"
                )

                report["mismatches"] += 1

                mismatch = True

                break

        if not mismatch:

            assert (
                item["checked_inputs"]
                == INPUTS_PER_PROGRAM
            )

            item["verdict"] = "PASS"

            report["programs_passed"] += 1

            if (
                result["selected"]
                == "verified_candidate"
            ):

                report["optimized_programs"] += 1

            else:

                report["baseline_programs"] += 1

    except Exception as exc:

        item["verdict"] = (
            "HOLD_COMPILATION_OR_INFRA"
        )

        item["error"] = str(exc)

        item["traceback"] = (
            traceback.format_exc()
        )

        report["compilation_failures"] += 1

    report["cases"].append(item)

    save_report()

    print(
        json.dumps(item),
        flush=True,
    )


report["elapsed_seconds"] = (
    time.perf_counter()-started
)

if report["mismatches"]:

    verdict = "FAIL_NATIVE_CORRECTNESS"

elif report["compilation_failures"]:

    verdict = "HOLD_COMPILATION_REVIEW"

elif (
    report["programs_passed"] != PROGRAMS
    or report["native_input_trials"] != 1000000
):

    verdict = "HOLD_INCOMPLETE_ACCEPTANCE"

elif not report["optimized_programs"]:

    verdict = "HOLD_NO_OPTIMIZED_PROGRAMS"

else:

    verdict = (
        "PASS_CORE_V015_DIFFERENTIAL"
    )

report["verdict"] = verdict

save_report()

print("\n=== SUPEROPT V0.15 SUMMARY ===")

for key in [
    "programs_planned",
    "programs_passed",
    "optimized_programs",
    "baseline_programs",
    "native_input_trials",
    "native_calls",
    "mismatches",
    "compilation_failures",
    "elapsed_seconds",
    "verdict",
]:
    print(f"{key}: {report[key]}")

raise SystemExit(
    0 if verdict ==
    "PASS_CORE_V015_DIFFERENTIAL"
    else 3
)
