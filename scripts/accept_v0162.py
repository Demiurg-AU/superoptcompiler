import collections
import ctypes
import hashlib
import itertools
import json
import os
import pathlib
import random
import subprocess

from benchmarks.external_integer import (
    extract,
    translate,
)

from frontend.multivar import (
    parse_expression,
    dag_cost,
)

from optimizer.bridge import optimize_combined

from verifier.integer_width import (
    prove_width,
    emit_width,
)

from verifier.alive_gate import verify_alive

ROOT = pathlib.Path.cwd()

OUT = pathlib.Path(os.environ["EVIDENCE"])

TYPES = {
    8:ctypes.c_uint8,
    16:ctypes.c_uint16,
    32:ctypes.c_uint32,
    64:ctypes.c_uint64,
}

repositories = [
    ROOT/"third_party/alive2-v21",
    ROOT/"third_party/souper",
]

report = {
    "project":"SuperOptCompiler",
    "version":"0.16.2",
    "architecture":"standalone",
    "files_scanned":0,
    "functions_discovered":0,
    "supported_functions":0,
    "supported_widths":{},
    "cases":[],
    "passed":0,
    "failed":0,
    "optimized":0,
    "baseline":0,
    "native_inputs":0,
    "native_calls":0,
    "performance_gate":"OPEN",
    "global_target_110":"NOT_PROVEN",
    "production_release":"HOLD",
}

skipped = collections.Counter()

cases = []

seen = set()


def save():

    (OUT/"report.json").write_text(
        json.dumps(report,indent=2)+"\n"
    )


def run(args):

    return subprocess.check_output(
        list(map(str,args)),
        text=True,
        stderr=subprocess.STDOUT,
        timeout=120,
    )


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=== EXTERNAL INTEGER DISCOVERY ===")

for repo in repositories:

    revision = run([
        "git","-C",repo,
        "rev-parse","HEAD",
    ]).strip()

    for relative in run([
        "git","-C",repo,
        "ls-files",
    ]).splitlines():

        if not relative.endswith(".ll"):
            continue

        path = repo/relative

        if not path.is_file():
            continue

        report["files_scanned"] += 1

        for function in extract(
            path.read_text(errors="replace")
        ):

            report["functions_discovered"] += 1

            try:

                item = translate(function)

            except ValueError as exc:

                skipped[str(exc)] += 1
                continue

            key = (
                item["width"],
                item["expression"],
                item["parameters"],
            )

            if key in seen:

                skipped["DUPLICATE"] += 1
                continue

            seen.add(key)

            item.update({
                "repository":repo.name,
                "revision":revision,
                "source_file":relative,
                "source_sha256":sha(path),
                "function":function["name"],
            })

            cases.append(item)

report["supported_functions"] = len(cases)

report["supported_widths"] = dict(
    collections.Counter(
        item["width"] for item in cases
    )
)

report["skipped"] = dict(skipped)

print("FILES_SCANNED:",
      report["files_scanned"])

print("FUNCTIONS_DISCOVERED:",
      report["functions_discovered"])

print("SUPPORTED_FUNCTIONS:",
      len(cases))

print("SUPPORTED_WIDTHS:",
      report["supported_widths"])

print("SKIPPED:",dict(skipped))

# Freeze the corpus before optimization.

cases.sort(
    key=lambda item:hashlib.sha256(
        (
            item["repository"]
            + item["source_file"]
            + item["function"]
        ).encode()
    ).hexdigest()
)

# Stratified selection: up to eight cases
# from each supported integer width.

selected = []

for width in TYPES:

    group = [
        item for item in cases
        if item["width"] == width
    ]

    selected.extend(group[:8])

report["selected_functions"] = len(selected)

(OUT/"external-corpus.json").write_text(
    json.dumps(selected,indent=2)+"\n"
)

if len(selected) < 8:

    report["verdict"] = "HOLD_EXTERNAL_COVERAGE"

    save()

    raise SystemExit(3)


def compile_native(ir,path):

    source = path.with_suffix(".ll")

    source.write_text(ir)

    run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        source,
    ])

    run([
        "clang-22",
        "-O3",
        "-march=tigerlake",
        "-shared",
        "-fPIC",
        source,
        "-o",path,
    ])


def load(path,width,arity):

    library = ctypes.CDLL(
        str(path.resolve())
    )

    function = library.superopt

    function.argtypes = [
        TYPES[width]
    ]*arity

    function.restype = TYPES[width]

    return library,function


print("=== EXTERNAL INTEGER ACCEPTANCE ===")

for index,case in enumerate(selected):

    directory = OUT/f"case-{index:02d}"

    directory.mkdir()

    width = case["width"]

    parameters = tuple(case["parameters"])

    mask = (1 << width)-1

    item = {
        "id":index,
        "width":width,
        "expression":case["expression"],
        "source_file":case["source_file"],
        "function":case["function"],
        "verdict":"HOLD",
        "checked_inputs":0,
    }

    try:

        source = parse_expression(
            case["expression"],
            parameters,
        )

        candidate,trace = optimize_combined(
            source,parameters
        )

        # Existing optimizer works in i64.
        # Acceptance happens independently
        # at the exact original bit width.

        proof = prove_width(
            source,
            candidate,
            parameters,
            width,
        )

        if (
            proof["verdict"] != "PASS"
            or dag_cost(candidate) >= dag_cost(source)
        ):

            candidate = source

        reference_ir = case["reference_llvm"]

        candidate_ir = emit_width(
            candidate,parameters,width
        )

        proofs = [
            verify_alive(
                reference_ir,
                candidate_ir,
                directory/"forward",
            ),
            verify_alive(
                candidate_ir,
                reference_ir,
                directory/"reverse",
            ),
        ]

        if any(
            p["verdict"] != "PASS"
            for p in proofs
        ):

            # Do not execute an unproven
            # external translation.

            raise RuntimeError(
                "EXTERNAL_ALIVE2_NOT_VERIFIED:"
                +json.dumps(proofs)
            )

        (directory/"trace.json").write_text(
            json.dumps(trace,indent=2)
        )

        item["proof"] = proof

        item["alive2"] = proofs

        reference = directory/"reference.so"

        optimized = directory/"candidate.so"

        compile_native(
            reference_ir,reference
        )

        compile_native(
            candidate_ir,optimized
        )

        lib_a,a = load(
            reference,width,len(parameters)
        )

        lib_b,b = load(
            optimized,width,len(parameters)
        )

        oracle = compile(
            case["expression"],
            "<external-oracle>",
            "eval",
        )

        edges = sorted({
            0,1,2,
            mask,
            mask-1,
            (1 << (width-1))-1,
            1 << (width-1),
        })

        rng = random.Random(
            20261204+index
        )

        boundary = itertools.product(
            edges,
            repeat=len(parameters),
        )

        random_inputs = (
            tuple(
                rng.getrandbits(width)
                for _ in parameters
            )
            for _ in range(10000)
        )

        for values in itertools.chain(
            boundary,
            random_inputs,
        ):

            expected = eval(
                oracle,
                {"__builtins__":{}},
                dict(zip(parameters,values)),
            )&mask

            av = a(*values)

            bv = b(*values)

            report["native_inputs"] += 1

            report["native_calls"] += 2

            item["checked_inputs"] += 1

            if av != expected or bv != expected:

                witness = {
                    "inputs":values,
                    "oracle":expected,
                    "reference":av,
                    "candidate":bv,
                }

                (directory/"mismatch.json").write_text(
                    json.dumps(witness,indent=2)
                )

                raise RuntimeError(
                    "NATIVE_MISMATCH"
                )

        improved = (
            dag_cost(candidate)
            < dag_cost(source)
        )

        report[
            "optimized" if improved
            else "baseline"
        ] += 1

        item.update({
            "dag_before":dag_cost(source),
            "dag_after":dag_cost(candidate),
            "candidate":candidate,
            "reference_sha256":sha(reference),
            "candidate_sha256":sha(optimized),
            "verdict":"PASS",
        })

        report["passed"] += 1

    except Exception as exc:

        item["error"] = str(exc)

        item["verdict"] = (
            "FAIL" if str(exc) == "NATIVE_MISMATCH"
            else "HOLD"
        )

        report["failed"] += 1

    report["cases"].append(item)

    save()

    print(
        json.dumps(item),
        flush=True,
    )

report["verdict"] = (
    "PASS_CORE_V0162_EXTERNAL_INTEGER"
    if report["failed"] == 0
    and report["passed"] == len(selected)
    else "HOLD_EXTERNAL_REVIEW"
)

save()

print("\n=== EXTERNAL INTEGER SUMMARY ===")

for key in [
    "files_scanned",
    "functions_discovered",
    "supported_functions",
    "supported_widths",
    "selected_functions",
    "passed",
    "failed",
    "optimized",
    "baseline",
    "native_inputs",
    "native_calls",
    "performance_gate",
    "global_target_110",
    "verdict",
]:

    print(key+":",report[key])

raise SystemExit(
    0 if report["verdict"] ==
    "PASS_CORE_V0162_EXTERNAL_INTEGER"
    else 3
)
