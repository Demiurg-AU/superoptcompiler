import collections
import ctypes
import hashlib
import json
import os
import pathlib
import random
import statistics
import subprocess
import time

from benchmarks.external_ir import (
    extract_functions,
    translate,
)

from runtime.compiler import compile_program

from verifier.alive_gate import verify_alive

ROOT = pathlib.Path.cwd()

OUT = pathlib.Path(
    os.environ["EVIDENCE"]
)

MASK = (1 << 64)-1

LIMIT = 32

rng = random.Random(20261216)

repositories = [
    ROOT/"third_party/alive2-v21",
    ROOT/"third_party/souper",
]

report = {
    "project":"SuperOptCompiler",
    "version":"0.16",
    "source_commit":subprocess.check_output(
        ["git","rev-parse","HEAD"],
        text=True,
    ).strip(),
    "repositories":[],
    "source_files_scanned":0,
    "functions_discovered":0,
    "supported_functions":0,
    "skipped":{},
    "cases":[],
    "wins":0,
    "ties_or_uncertain":0,
    "losses":0,
    "noise_abstentions":0,
    "global_target_110":"NOT_PROVEN",
    "production_release":"HOLD",
}

skipped = collections.Counter()

cases = []

seen = set()


def run(args):

    result = subprocess.run(
        list(map(str,args)),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )

    return result.stdout


def sha(path):

    return hashlib.sha256(
        pathlib.Path(path).read_bytes()
    ).hexdigest()


print("=== EXTERNAL CORPUS DISCOVERY ===")

for repository in repositories:

    revision = run([
        "git","-C",repository,
        "rev-parse","HEAD",
    ]).strip()

    report["repositories"].append({
        "name":repository.name,
        "revision":revision,
    })

    tracked = run([
        "git","-C",repository,
        "ls-files",
    ]).splitlines()

    for relative in tracked:

        if not relative.endswith(".ll"):
            continue

        path = repository/relative

        if not path.is_file():
            continue

        report["source_files_scanned"] += 1

        text = path.read_text(
            errors="replace"
        )

        for function in extract_functions(text):

            report["functions_discovered"] += 1

            try:

                expression,parameters,llvm = (
                    translate(function)
                )

            except ValueError as exc:

                skipped[str(exc)] += 1
                continue

            key = expression,parameters

            if key in seen:

                skipped["DUPLICATE"] += 1
                continue

            seen.add(key)

            cases.append({
                "repository":repository.name,
                "revision":revision,
                "source_file":relative,
                "source_sha256":sha(path),
                "function":function["name"],
                "expression":expression,
                "parameters":parameters,
                "reference_llvm":llvm,
            })

report["supported_functions"] = len(cases)

report["skipped"] = dict(skipped)

# Freeze the corpus before executing optimizations.

cases.sort(
    key=lambda item:hashlib.sha256(
        (
            item["repository"]
            + item["source_file"]
            + item["function"]
        ).encode()
    ).hexdigest()
)

cases = cases[:LIMIT]

(OUT/"external-corpus.json").write_text(
    json.dumps(cases,indent=2)+"\n"
)

print("FILES_SCANNED:",
      report["source_files_scanned"])

print("FUNCTIONS_DISCOVERED:",
      report["functions_discovered"])

print("SUPPORTED_FUNCTIONS:",
      report["supported_functions"])

print("SELECTED_FUNCTIONS:",len(cases))

print("SKIPPED:",json.dumps(report["skipped"]))


def save():

    (OUT/"report.json").write_text(
        json.dumps(report,indent=2)+"\n"
    )


if len(cases) < 8:

    report["verdict"] = "HOLD_EXTERNAL_COVERAGE"

    save()

    raise SystemExit(3)


cpu = min(os.sched_getaffinity(0))

os.sched_setaffinity(0,{cpu})

report["cpu"] = cpu


def load(path,count):

    library = ctypes.CDLL(str(path))

    function = library.superopt

    function.argtypes = [
        ctypes.c_uint64
    ]*count

    function.restype = ctypes.c_uint64

    return library,function


def measure(fn,repeats):

    start = time.perf_counter_ns()

    fn(repeats)

    return time.perf_counter_ns()-start


def paired(a,b,repeats,seed):

    generator = random.Random(seed)

    orders = [True]*15+[False]*16

    generator.shuffle(orders)

    ratios = []

    for order in orders:

        if order:

            ta = measure(a,repeats)
            tb = measure(b,repeats)

        else:

            tb = measure(b,repeats)
            ta = measure(a,repeats)

        ratios.append(ta/tb)

    bootstrap = sorted(
        statistics.median(
            generator.choices(
                ratios,k=len(ratios)
            )
        )
        for _ in range(5000)
    )

    return {
        "median":statistics.median(ratios),
        "interval_95":[
            bootstrap[125],
            bootstrap[4874],
        ],
        "samples":ratios,
    }


def make_batch(
    directory,
    reference,
    candidate,
    count,
):

    # Native batch driver, avoiding Python ctypes
    # overhead for every timed scalar operation.

    parameters = ",".join(
        ["uint64_t"]*count
    )

    arguments = ",".join(
        ["v","y","z"][:count]
    )

    code = f'''
#include <stdint.h>
#include <stddef.h>

typedef uint64_t (*kernel_t)({parameters});

uint64_t bench(
    kernel_t fn,
    uint64_t n
) {{
    uint64_t v = 123456789;
    uint64_t y = 987654321;
    uint64_t z = 314159265;

    for (uint64_t i=0; i<n; ++i) {{
        v = fn({arguments});
        y += 0x9e3779b97f4a7c15ULL;
        z ^= y;
    }}

    return v ^ y ^ z;
}}
'''

    source = directory/"batch.c"
    binary = directory/"batch.so"

    source.write_text(code)

    run([
        "clang-22",
        "-O3",
        "-march=tigerlake",
        "-shared",
        "-fPIC",
        source,
        "-o",binary,
    ])

    library = ctypes.CDLL(str(binary))

    driver = library.bench

    driver.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]

    driver.restype = ctypes.c_uint64

    ap = ctypes.cast(
        reference,ctypes.c_void_p
    )

    bp = ctypes.cast(
        candidate,ctypes.c_void_p
    )

    def a(n):
        return driver(ap,n)

    def b(n):
        return driver(bp,n)

    assert a(10000) == b(10000)

    return a,b


failures = 0

correctness_inputs = 0

print("=== EXTERNAL NATIVE ACCEPTANCE ===")

for index,case in enumerate(cases):

    directory = OUT/f"case-{index:02d}"

    directory.mkdir()

    item = {
        "id":index,
        "repository":case["repository"],
        "source_file":case["source_file"],
        "function":case["function"],
        "expression":case["expression"],
        "verdict":"HOLD",
    }

    try:

        parameters = tuple(
            case["parameters"]
        )

        reference_ir = (
            directory/"reference.ll"
        )

        reference_ir.write_text(
            case["reference_llvm"]
        )

        reference_so = (
            directory/"reference.so"
        )

        run([
            "opt-22",
            "-passes=verify",
            "-disable-output",
            reference_ir,
        ])

        run([
            "clang-22",
            "-O3",
            "-march=tigerlake",
            "-shared",
            "-fPIC",
            reference_ir,
            "-o",reference_so,
        ])

        compiled = compile_program(
            case["expression"],
            parameters,
            directory/"compiled",
            kind="scalar",
            selection="verified",
        )

        assert compiled["verdict"] == \
            "PASS_CODEGEN"

        # Verify the original external LLVM instructions
        # against the actual selected generated LLVM IR.

        selected = compiled["selected"]

        if selected == "verified_candidate":

            candidate_ir = (
                directory/
                "compiled/candidate/lowered.ll"
            )

        else:

            candidate_ir = (
                directory/
                "compiled/original/lowered.ll"
            )

        proofs = [
            verify_alive(
                reference_ir.read_text(),
                candidate_ir.read_text(),
                directory/"external-proof-forward",
            ),
            verify_alive(
                candidate_ir.read_text(),
                reference_ir.read_text(),
                directory/"external-proof-reverse",
            ),
        ]

        item["external_proofs"] = proofs

        if any(
            proof["verdict"] != "PASS"
            for proof in proofs
        ):

            raise RuntimeError(
                "EXTERNAL_TRANSLATION_NOT_VERIFIED"
            )

        reference_lib,a = load(
            reference_so,
            len(parameters),
        )

        candidate_lib,b = load(
            compiled["native_binary"],
            len(parameters),
        )

        code = compile(
            case["expression"],
            "<external-oracle>",
            "eval",
        )

        for _ in range(10000):

            values = tuple(
                rng.getrandbits(64)
                for _ in parameters
            )

            expected = eval(
                code,
                {"__builtins__":{}},
                dict(zip(parameters,values)),
            ) & MASK

            av = a(*values)
            bv = b(*values)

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
                    "NATIVE_DIFFERENTIAL_MISMATCH"
                )

            correctness_inputs += 1

        item["correctness"] = "PASS"

        batch_a,batch_b = make_batch(
            directory,a,b,len(parameters)
        )

        repeats = 100000

        while (
            measure(batch_a,repeats)
            < 15_000_000
            and repeats < 10000000
        ):

            repeats *= 2

        aa = paired(
            batch_a,batch_a,
            repeats,20261216+index,
        )

        ab = paired(
            batch_a,batch_b,
            repeats,20261217+index,
        )

        noise = max(
            abs(aa["median"]-1),
            *[
                abs(v-1)
                for v in aa["interval_95"]
            ],
        )

        low,high = ab["interval_95"]

        margin = max(0.02,noise)

        if noise > 0.05:

            verdict = "ABSTAIN_NOISE"
            report["noise_abstentions"] += 1

        elif low > 1+margin:

            verdict = "WIN"
            report["wins"] += 1

        elif high < 1/(1+margin):

            verdict = "LOSS"
            report["losses"] += 1

        else:

            verdict = "TIE_OR_UNCERTAIN"
            report["ties_or_uncertain"] += 1

        item["measurement"] = {
            "AA":aa,
            "AB":ab,
            "noise":noise,
            "repeats":repeats,
            "verdict":verdict,
        }

        item["selection"] = selected

        item["dag_before"] = (
            compiled["dag_before"]
        )

        item["dag_after"] = (
            compiled["dag_after"]
        )

        item["target_110"] = (
            "PASS_LOCAL_CASE"
            if verdict == "WIN"
            and low >= 1.10
            else "NOT_PROVEN"
        )

        item["verdict"] = "PASS"

        print(json.dumps({
            "case":index,
            "expression":case["expression"],
            "correctness":"PASS",
            "speedup":ab["median"],
            "interval_95":ab["interval_95"],
            "performance":verdict,
            "noise":noise,
        }),flush=True)

    except Exception as exc:

        failures += 1

        item["error"] = str(exc)

        item["verdict"] = (
            "HOLD_EXTERNAL_CASE"
        )

        print(json.dumps(item),flush=True)

    report["cases"].append(item)

    save()

report["correctness_inputs"] = correctness_inputs

report["failures"] = failures

report["selected_functions"] = len(cases)

report["performance_gate"] = (
    "FAIL_REGRESSION"
    if report["losses"]
    else "PASS_LOCAL_WIN"
    if report["wins"]
    else "NOT_PROVEN"
)

report["verdict"] = (
    "PASS_CORE_V016_EXTERNAL_SUBSET"
    if failures == 0
    else "HOLD_EXTERNAL_REVIEW"
)

save()

print("\n=== EXTERNAL ACCEPTANCE SUMMARY ===")

for key in [
    "source_files_scanned",
    "functions_discovered",
    "supported_functions",
    "selected_functions",
    "correctness_inputs",
    "wins",
    "losses",
    "ties_or_uncertain",
    "noise_abstentions",
    "failures",
    "performance_gate",
    "global_target_110",
    "verdict",
]:

    print(key+":",report[key])

raise SystemExit(
    0 if failures == 0 else 3
)
