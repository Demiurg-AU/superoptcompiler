import hashlib
import json
import os
import pathlib
import random
import re
import statistics
import time

import numpy as np

from frontend.multivar import (
    parse_expression,
    dag_cost,
    run,
)

from optimizer.bridge import optimize_combined

from optimizer.polynomial import (
    optimize_polynomial,
    prove_i32,
    variables_used,
)

from frontend.vector_i32 import (
    prove_bounds,
    compile_kernel,
    prepare,
)

from verifier.alive_gate import verify_alive

root = pathlib.Path(os.environ["EVIDENCE"])

P = ("x","y","z")

source = parse_expression(
    "x*y+x*z-(y+z)*(x-1)",
    P,
)

candidate,trace = optimize_polynomial(
    source,P
)

assert trace["accepted"]

assert dag_cost(candidate) == 1

assert variables_used(candidate) == {
    "y","z"
}

assert prove_i32(
    source,candidate,P
) == "PASS"

print("POLYNOMIAL_NORMALIZATION: PASS")

# Restore the previously proven MBA capability.

mba = parse_expression(
    "2*(x|255)-(x^255)",P
)

mba_candidate,mba_trace = (
    optimize_combined(mba,P)
)

assert dag_cost(mba_candidate) == 1

print("LEGACY_OPTIMIZER_BRIDGE: PASS")

(root/"legacy-bridge.json").write_text(
    json.dumps(mba_trace,indent=2)
)

# Re-run the actual Alive2 semantic witnesses.

previous = pathlib.Path(
    "evidence/polynomial-i32-WXpFq5R1"
)

old_report = json.loads(
    (previous/"report.json").read_text()
)

alive_results = []

for item in old_report:

    name = item["name"]

    directory = previous/name

    result = verify_alive(
        (directory/"source.ll").read_text(),
        (directory/"target.ll").read_text(),
        root/"alive2"/name,
    )

    if result["verdict"] != item["expected"]:

        raise RuntimeError(
            "ALIVE2_SEMANTIC_REGRESSION"
        )

    alive_results.append({
        "name":name,
        "result":result,
    })

assert len(alive_results) == 6

print("ALIVE2_SEMANTICS: PASS")

bounds = prove_bounds()

assert all(
    value == "PASS"
    for value in bounds.values()
)

print("SMT_BOUNDARY_LEMMAS:",bounds)

(root/"bounds.json").write_text(
    json.dumps(bounds,indent=2)
)

# Compare LLVM automatic vectorization
# and explicitly generated SIMD.

libraries = {
    "llvm_baseline":compile_kernel(
        source,P,
        root/"llvm_baseline",
        vector=False,
    ),
    "superopt_auto":compile_kernel(
        candidate,P,
        root/"superopt_auto",
        vector=False,
    ),
    "superopt_explicit":compile_kernel(
        candidate,P,
        root/"superopt_explicit",
        vector=True,
    ),
}

ir = (
    root/"superopt_explicit/source.mlir"
).read_text()

assert "vector<8xi32>" in ir

assert "transfer_read %x[" not in ir

assert "memref.load %x[" not in ir

rng = np.random.default_rng(20261204)

sizes = [
    *range(0,40),
    63,64,65,
    127,128,129,
    255,256,257,
    1023,1024,1025,
    65535,65536,65537,
]

def arrays(n):

    values = tuple(
        rng.integers(
            0,1 << 32,
            size=n,
            dtype=np.uint32,
        )
        for _ in P
    )

    for value in values:

        edges = [
            0,1,
            0x7fffffff,
            0x80000000,
            0xffffffff,
        ]

        for i,edge in enumerate(edges[:n]):

            value[i] = edge

    return values


def reference(values):

    x,y,z = values

    original = (
        x*y+x*z
        -(y+z)*(x-np.uint32(1))
    )

    optimized = y+z

    assert np.array_equal(
        original,optimized
    )

    return original


checks = 0
elements = 0

sentinel = np.uint32(0xD3ADBE3F)

for n in sizes:

    values = arrays(n)

    expected = reference(values)

    for name,path in libraries.items():

        before = [
            item.copy()
            for item in values
        ]

        backing = np.full(
            n+32,sentinel,
            dtype=np.uint32,
        )

        output = backing[16:16+n]

        prepare(
            path,values,output
        )()

        assert np.array_equal(
            expected,output
        ), (name,n)

        assert np.all(
            backing[:16] == sentinel
        )

        assert np.all(
            backing[-16:] == sentinel
        )

        assert all(
            np.array_equal(a,b)
            for a,b in zip(values,before)
        )

        checks += 1
        elements += n

print("NATIVE_ARRAY_CHECKS:",checks)

print("NATIVE_ELEMENTS:",elements)

# Verify the actual generated SIMD instructions.

assembly = (
    root/"superopt_explicit/kernel.asm"
).read_text()

simd = bool(
    re.search(
        r"\bvpaddd\b[^\n]*%ymm",
        assembly,
    )
)

print(
    "AVX2_256BIT:",
    "PASS" if simd else "NOT_PROVEN",
)

# Native performance tests with AA calibration.

cpu = min(os.sched_getaffinity(0))

os.sched_setaffinity(0,{cpu})

N = 262144
ROUNDS = 21
REPEATS = 64

values = arrays(N)

expected = reference(values)

out_a = np.empty(N,dtype=np.uint32)
out_b = np.empty_like(out_a)

baseline = prepare(
    libraries["llvm_baseline"],
    values,out_a,
)

baseline_2 = prepare(
    libraries["llvm_baseline"],
    values,out_b,
)

def measure(fn):

    start = time.perf_counter_ns()

    for _ in range(REPEATS):
        fn()

    return time.perf_counter_ns()-start


def paired(a,b):

    samples = []

    for _ in range(4):
        a()
        b()

    for i in range(ROUNDS):

        if i % 2:
            tb,ta = measure(b),measure(a)

        else:
            ta,tb = measure(a),measure(b)

        samples.append(ta/tb)

    generator = random.Random(20261204)

    medians = sorted(
        statistics.median(
            generator.choices(
                samples,k=len(samples)
            )
        )
        for _ in range(5000)
    )

    return {
        "median":statistics.median(samples),
        "interval_95":[
            medians[125],
            medians[4874],
        ],
        "samples":samples,
    }


aa = paired(
    baseline,baseline_2
)

noise = max(
    abs(aa["median"]-1),
    *[
        abs(x-1)
        for x in aa["interval_95"]
    ],
)

measurements = {}

for name in (
    "superopt_auto",
    "superopt_explicit",
):

    fn = prepare(
        libraries[name],
        values,out_b,
    )

    result = paired(baseline,fn)

    assert np.array_equal(
        expected,out_a
    )

    assert np.array_equal(
        expected,out_b
    )

    low,high = result["interval_95"]

    margin = max(0.02,noise)

    verdict = (
        "ABSTAIN_NOISE"
        if noise > 0.05
        else "WIN"
        if low > 1+margin
        else "LOSS"
        if high < 1-margin
        else "TIE_OR_UNCERTAIN"
    )

    result["verdict"] = verdict

    result["target_110"] = (
        "PASS_LOCAL_CASE"
        if verdict == "WIN"
        and low >= 1.10
        else "NOT_PROVEN"
    )

    measurements[name] = result

    print(name,json.dumps(result))

report = {
    "project":"SuperOptCompiler",
    "version":"0.13",
    "architecture":"standalone",
    "scope":"modular i32 polynomial SIMD",
    "source":source,
    "candidate":candidate,
    "operations_before":dag_cost(source),
    "operations_after":dag_cost(candidate),
    "eliminated_input":"x",
    "polynomial_proof":"PASS",
    "alive2_expected_verdicts":len(alive_results),
    "alive2_results":alive_results,
    "boundary_lemmas":bounds,
    "native_array_checks":checks,
    "native_elements":elements,
    "simd_256bit_confirmed":simd,
    "legacy_bridge":"PASS",
    "AA":aa,
    "noise":noise,
    "performance":measurements,
    "full_memory_semantic_proof":
        "NOT_IMPLEMENTED",
    "global_target_110":
        "NOT_PROVEN",
    "verdict":(
        "PASS_CORE_V013_POLYNOMIAL_SIMD"
        if simd
        else "ABSTAIN_SIMD_CODEGEN"
    ),
}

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

print("\n=== SUPEROPT V0.13 FINAL ===")

print(json.dumps(report,indent=2))

print("EVIDENCE_HASH_CHECK: PASS")

print("EVIDENCE_DIRECTORY:",root)

if not simd:
    raise SystemExit(3)
