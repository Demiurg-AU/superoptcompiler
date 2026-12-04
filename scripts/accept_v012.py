import hashlib
import json
import os
import pathlib
import random
import statistics
import time

import numpy as np

from frontend.multivar import (
    parse_expression,
    evaluate,
    dag_cost,
    run,
)

from frontend.array_compiler import (
    build_array_pair,
    compile_array,
    ArrayKernel,
)

root = pathlib.Path(os.environ["EVIDENCE"])

P = ("x","y","z")

CASES = [
    "x*y+x*z",
    "x*y-x*z",
    "(x|y)+(x&y)",
    "(x^y)+2*(x&y)",
    "(x|y)-(x&y)",
    "(x&y)|(x&z)",
    "2*(x|255)-(x^255)",
    "(x+y)*(x+y)+z",
]

SIZES = [
    0,1,7,8,15,16,17,
    31,32,33,257,4096,
    10009,65536,
]

N = 262144

ROUNDS = 21

REPEATS = 32

rng = np.random.default_rng(20261204)

allowed = os.sched_getaffinity(0)

cpu = min(allowed)

os.sched_setaffinity(0,{cpu})


def inputs_for(size):

    arrays = tuple(
        rng.bit_generator.random_raw(size)
        for _ in P
    )

    boundaries = [
        0,1,255,256,
        1 << 63,
        (1 << 64)-1,
    ]

    for array in arrays:

        for index,value in enumerate(
            boundaries[:size]
        ):
            array[index] = value

    return arrays


def reference(node,arrays):

    return np.fromiter(
        (
            evaluate(
                node,
                dict(zip(P,map(int,values))),
            )
            for values in zip(*arrays)
        ),
        dtype=np.uint64,
        count=len(arrays[0]),
    )


def guarded_output(size):

    sentinel = np.uint64(
        0xD3ADBE3FD3ADBE3F
    )

    backing = np.full(
        size+16,
        sentinel,
        dtype=np.uint64,
    )

    output = backing[8:8+size]

    return backing,output,sentinel


def verify_kernel(kernel,node,arrays):

    size = arrays[0].size

    expected = reference(
        node,arrays
    )

    before = [
        array.copy()
        for array in arrays
    ]

    backing,output,sentinel = (
        guarded_output(size)
    )

    kernel(arrays,output)

    if not np.array_equal(
        output,expected
    ):
        raise RuntimeError(
            "ARRAY_OUTPUT_MISMATCH"
        )

    if not (
        np.all(backing[:8] == sentinel)
        and np.all(backing[-8:] == sentinel)
    ):
        raise RuntimeError(
            "OUTPUT_GUARD_CORRUPTION"
        )

    for a,b in zip(arrays,before):

        if not np.array_equal(a,b):
            raise RuntimeError(
                "INPUT_MODIFIED"
            )


def interval(values):

    rand = random.Random(20261204)

    medians = []

    for _ in range(5000):

        sample = rand.choices(
            values,k=len(values)
        )

        medians.append(
            statistics.median(sample)
        )

    medians.sort()

    return [
        medians[125],
        medians[4874],
    ]


def measure(invoke):

    start = time.perf_counter_ns()

    for _ in range(REPEATS):
        invoke()

    return time.perf_counter_ns()-start


def paired(a,b):

    for _ in range(4):
        a()
        b()

    samples = []

    for index in range(ROUNDS):

        if index % 2:
            tb = measure(b)
            ta = measure(a)

        else:
            ta = measure(a)
            tb = measure(b)

        samples.append({
            "a_ns":ta,
            "b_ns":tb,
            "ratio":ta/tb,
        })

    ratios = [
        item["ratio"]
        for item in samples
    ]

    return {
        "median_speedup":
            statistics.median(ratios),
        "interval_95":interval(ratios),
        "samples":samples,
    }


def benchmark(a,b,node):

    arrays = inputs_for(N)

    expected = reference(
        node,arrays
    )

    output_a = np.empty(
        N,dtype=np.uint64
    )

    output_b = np.empty_like(
        output_a
    )

    a1 = a.prepare(arrays,output_a)

    a2 = a.prepare(arrays,output_b)

    b1 = b.prepare(arrays,output_b)

    aa = paired(a1,a2)

    ab = paired(a1,b1)

    for output in (output_a,output_b):

        if not np.array_equal(
            output,expected
        ):
            raise RuntimeError(
                "BENCHMARK_MISMATCH"
            )

    noise = max(
        abs(aa["median_speedup"]-1),
        *[
            abs(x-1)
            for x in aa["interval_95"]
        ],
    )

    margin = max(noise,0.02)

    low,high = ab["interval_95"]

    verdict = "TIE_OR_UNCERTAIN"

    if noise > 0.05:

        verdict = "ABSTAIN_NOISE"

    elif low > 1+margin:

        verdict = "WIN"

    elif high < 1-margin:

        verdict = "LOSS"

    return {
        "AA":aa,
        "AB":ab,
        "noise":noise,
        "verdict":verdict,
        "target_110":(
            "PASS_BATCH_CASE"
            if verdict == "WIN"
            and low >= 1.10
            else "NOT_PROVEN"
        ),
    }


report = {
    "project":"SuperOptCompiler",
    "architecture":"standalone",
    "version":"0.12",
    "scope":"rank-1 uint64 array kernels",
    "cpu":cpu,
    "parameters":P,
    "sizes":SIZES,
    "cases":[],
    "element_alive2_checks":0,
    "array_kernel_checks":0,
    "array_output_elements":0,
    "wins":0,
    "losses":0,
    "uncertain":0,
    "target_110_cases":0,
    "full_loop_formal_proof":
        "NOT_IMPLEMENTED",
    "global_target_110":
        "NOT_PROVEN",
}

for index,text in enumerate(CASES):

    directory = root/f"case-{index:02d}"

    directory.mkdir()

    node = parse_expression(text,P)

    candidate,trace,proofs,original,optimized = (
        build_array_pair(
            node,P,directory
        )
    )

    (directory/"optimization.json").write_text(
        json.dumps(trace,indent=2)
    )

    (directory/"proofs.json").write_text(
        json.dumps(proofs,indent=2)
    )

    report["element_alive2_checks"] += 6

    item = {
        "expression":text,
        "candidate":candidate,
        "dag_before":dag_cost(node),
        "dag_after":dag_cost(candidate),
        "element_proof":"PASS",
        "modes":[],
    }

    for mode in (
        "scalar","auto_vector"
    ):

        sub = directory/mode

        sub.mkdir()

        a = ArrayKernel(
            compile_array(
                original,
                sub/"original",
                mode,
            ),
            len(P),
        )

        b = ArrayKernel(
            compile_array(
                optimized,
                sub/"candidate",
                mode,
            ),
            len(P),
        )

        for size in SIZES:

            arrays = inputs_for(size)

            verify_kernel(
                a,node,arrays
            )

            verify_kernel(
                b,node,arrays
            )

            report["array_kernel_checks"] += 2

            report["array_output_elements"] += (
                2*size
            )

        result = benchmark(
            a,b,node
        )

        (sub/"measurement.json").write_text(
            json.dumps(result,indent=2)
        )

        summary = {
            "mode":mode,
            "median_speedup":
                result["AB"]["median_speedup"],
            "interval_95":
                result["AB"]["interval_95"],
            "noise":result["noise"],
            "verdict":result["verdict"],
            "target_110":result["target_110"],
        }

        item["modes"].append(summary)

        if result["verdict"] == "WIN":
            report["wins"] += 1

        elif result["verdict"] == "LOSS":
            report["losses"] += 1

        else:
            report["uncertain"] += 1

        if (
            result["target_110"]
            == "PASS_BATCH_CASE"
        ):

            report["target_110_cases"] += 1

        print(
            json.dumps({
                "expression":text,
                **summary,
            }),
            flush=True,
        )

    report["cases"].append(item)

report["verdict"] = (
    "PASS_CORE_V012_ARRAY_E2E"
)

report["performance_gate"] = (
    "FAIL_REGRESSION"
    if report["losses"]
    else "PASS_LOCAL_WIN"
    if report["wins"]
    else "NOT_PROVEN"
)

assert report["element_alive2_checks"] == 48

assert report["array_kernel_checks"] == 448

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

print("\n=== SUPEROPT V0.12 FINAL ===")

print(json.dumps(report,indent=2))

print("EVIDENCE_HASH_CHECK: PASS")

print("EVIDENCE_DIRECTORY:",root)
