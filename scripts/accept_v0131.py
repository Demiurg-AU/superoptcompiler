import os
import pathlib
import hashlib
import json
import random
import statistics
import subprocess
import time
import re

import numpy as np

from frontend.vector_i32 import prepare

root = pathlib.Path(os.environ["EVIDENCE"])
baseline = pathlib.Path(os.environ["BASELINE"])

old = json.loads(
    (baseline/"report.json").read_text()
)

assert old["verdict"] == \
    "PASS_CORE_V013_POLYNOMIAL_SIMD"

names = [
    "llvm_baseline",
    "superopt_auto",
    "superopt_explicit",
]

libraries = {
    name: baseline/name/"kernel.so"
    for name in names
}

for path in libraries.values():
    assert path.is_file()


def command(args):

    result = subprocess.run(
        [str(x) for x in args],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    return result.stdout


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=== MACHINE CODE AUDIT ===")

audit = {}

for name in names:

    directory = root/"audit"/name

    directory.mkdir(
        parents=True,exist_ok=True
    )

    llvm = baseline/name/"kernel.ll"

    optimized = command([
        "opt-22",
        "-passes=default<O3>",
        "-S",
        llvm,
        "-o","-",
    ])

    (directory/"optimized.ll").write_text(
        optimized
    )

    assembly = command([
        "llvm-objdump-22",
        "--disassemble-symbols=kernel,_mlir_ciface_kernel",
        libraries[name],
    ])

    (directory/"kernel.asm").write_text(
        assembly
    )

    instructions = []

    for line in assembly.splitlines():

        match = re.match(
            r"^\s*[0-9a-f]+:\s+"
            r"(?:(?:[0-9a-f]{2})\s+)+"
            r"([a-z][a-z0-9.]*)\b",
            line,
        )

        if match:
            instructions.append(match.group(1))

    audit[name] = {
        "binary_sha256":digest(libraries[name]),
        "binary_size":libraries[name].stat().st_size,
        "static_instructions":len(instructions),
        "packed_adds":instructions.count("vpaddd"),
        "packed_multiplies":instructions.count("vpmulld"),
        "scalar_multiplies":sum(
            x.startswith("imul")
            for x in instructions
        ),
        "branches":sum(
            x.startswith("j")
            for x in instructions
        ),
        "assembly_sha256":digest(
            directory/"kernel.asm"
        ),
    }

    print(name,json.dumps(audit[name]))

(root/"machine-audit.json").write_text(
    json.dumps(audit,indent=2)
)

# Preserve the actual hardware environment.

for name,args in [
    ("cpu",["lscpu"]),
    ("memory",["free","-h"]),
    ("llvm",["clang-22","--version"]),
]:

    (root/f"{name}.txt").write_text(
        command(args)
    )

cpu = min(os.sched_getaffinity(0))

os.sched_setaffinity(0,{cpu})

rng = np.random.default_rng(20261204)

SIZES = [
    1024,
    16384,
    262144,
    1048576,
    4194304,
]

ROUNDS = 31

TARGET_NS = 20_000_000

MAX_REPEATS = 32768


def measure(fn,repeats):

    start = time.perf_counter_ns()

    for _ in range(repeats):
        fn()

    return time.perf_counter_ns()-start


def calibrate(fn):

    repeats = 1

    while True:

        elapsed = measure(fn,repeats)

        if (
            elapsed >= TARGET_NS
            or repeats >= MAX_REPEATS
        ):
            return repeats

        repeats = min(
            repeats*2,MAX_REPEATS
        )


def paired(a,b,repeats,seed):

    generator = random.Random(seed)

    orders = (
        [True]*(ROUNDS//2)
        + [False]*(ROUNDS-ROUNDS//2)
    )

    generator.shuffle(orders)

    rows = []

    for order in orders:

        if order:

            ta = measure(a,repeats)
            tb = measure(b,repeats)

        else:

            tb = measure(b,repeats)
            ta = measure(a,repeats)

        rows.append({
            "a_ns":ta,
            "b_ns":tb,
            "ratio":ta/tb,
            "order":"AB" if order else "BA",
        })

    ratios = [r["ratio"] for r in rows]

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
        "samples":rows,
    }


def classify(result,noise):

    if noise > 0.05:
        return "ABSTAIN_NOISE"

    low,high = result["interval_95"]

    margin = max(noise,0.02)

    if low > 1+margin:
        return "WIN"

    if high < 1/(1+margin):
        return "LOSS"

    return "TIE_OR_UNCERTAIN"


report = {
    "project":"SuperOptCompiler",
    "version":"0.13.1",
    "architecture":"standalone",
    "cpu":cpu,
    "baseline_sha256":digest(
        baseline/"report.json"
    ),
    "machine_audit":audit,
    "measurements":[],
    "dispatch_policy":[],
    "global_target_110":"NOT_PROVEN",
}

print("=== ADAPTIVE BACKEND BENCHMARK ===")

for n in SIZES:

    arrays = tuple(
        rng.integers(
            0,1 << 32,
            size=n,
            dtype=np.uint32,
        )
        for _ in range(3)
    )

    x,y,z = arrays

    reference = (
        x*y+x*z
        -(y+z)*(x-np.uint32(1))
    )

    assert np.array_equal(
        reference,y+z
    )

    # All candidates use exactly the same buffers.
    # This removes the systematic difference
    # between separate A/B output allocations.

    output = np.empty(
        n,dtype=np.uint32
    )

    functions = {
        name:prepare(
            libraries[name],
            arrays,output,
        )
        for name in names
    }

    # Validate each candidate individually.

    for name,fn in functions.items():

        output.fill(
            np.uint32(0xD3ADBE3F)
        )

        fn()

        if not np.array_equal(
            output,reference
        ):
            raise RuntimeError(
                f"NATIVE_MISMATCH:{name}:{n}"
            )

    a = functions["llvm_baseline"]

    for fn in functions.values():
        for _ in range(10):
            fn()

    repeats = calibrate(a)

    # Independent handles to the same baseline
    # function with identical arrays.

    a2 = prepare(
        libraries["llvm_baseline"],
        arrays,output,
    )

    aa = paired(
        a,a2,repeats,20261204+n
    )

    noise = max(
        abs(aa["median"]-1),
        *[
            abs(v-1)
            for v in aa["interval_95"]
        ],
    )

    item = {
        "size":n,
        "repeats":repeats,
        "logical_working_set_bytes":n*16,
        "AA":aa,
        "noise":noise,
        "candidates":{},
    }

    selected = "llvm_baseline"
    selected_score = 1.0

    order = names[1:].copy()

    random.Random(n).shuffle(order)

    for name in order:

        result = paired(
            a,
            functions[name],
            repeats,
            20261204+n,
        )

        verdict = classify(
            result,noise
        )

        result["verdict"] = verdict

        result["target_110"] = (
            "PASS_LOCAL_CASE"
            if verdict == "WIN"
            and result["interval_95"][0] >= 1.10
            else "NOT_PROVEN"
        )

        item["candidates"][name] = result

        lower_bound = result["interval_95"][0]

        if (
            verdict == "WIN"
            and lower_bound > selected_score
        ):

            selected = name
            selected_score = lower_bound

        print(json.dumps({
            "size":n,
            "backend":name,
            "median":result["median"],
            "interval_95":result["interval_95"],
            "noise":noise,
            "verdict":verdict,
        }),flush=True)

    # No extrapolation to untested array sizes.
    # Only a measured exact size may select
    # a non-baseline backend.

    decision = {
        "size":n,
        "selected_backend":selected,
        "binary_sha256":digest(
            libraries[selected]
        ),
        "reason":(
            "VERIFIED_LOCAL_WIN"
            if selected != "llvm_baseline"
            else "SAFE_BASELINE_FALLBACK"
        ),
    }

    report["dispatch_policy"].append(
        decision
    )

    report["measurements"].append(
        item
    )

    print("DISPATCH:",json.dumps(decision))

report["verdict"] = \
    "PASS_CORE_V0131_BACKEND_AUDIT"

results = [
    result
    for item in report["measurements"]
    for result in item["candidates"].values()
]

report["wins"] = sum(
    r["verdict"] == "WIN"
    for r in results
)

report["losses"] = sum(
    r["verdict"] == "LOSS"
    for r in results
)

report["noise_abstentions"] = sum(
    r["verdict"] == "ABSTAIN_NOISE"
    for r in results
)

report["local_110_cases"] = sum(
    r["target_110"] == "PASS_LOCAL_CASE"
    for r in results
)

policy = {
    "scope":"exact tested sizes only",
    "default_backend":"llvm_baseline",
    "default_binary_sha256":digest(
        libraries["llvm_baseline"]
    ),
    "entries":report["dispatch_policy"],
    "untested_size_policy":"USE_BASELINE",
    "unproven_candidate_policy":"USE_BASELINE",
}

(root/"dispatch-policy.json").write_text(
    json.dumps(policy,indent=2)
)

(root/"report.json").write_text(
    json.dumps(report,indent=2)
)

manifest = []

for file in sorted(root.rglob("*")):

    if file.is_file() and file.name != "SHA256SUMS":

        manifest.append(
            f"{digest(file)}  "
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

print("\n=== SUPEROPT V0.13.1 FINAL ===")

for key in [
    "wins",
    "losses",
    "noise_abstentions",
    "local_110_cases",
    "dispatch_policy",
    "global_target_110",
    "verdict",
]:
    print(
        key+":",
        json.dumps(report[key])
    )

print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:",root)
