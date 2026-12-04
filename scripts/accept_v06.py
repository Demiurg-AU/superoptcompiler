import ctypes
import hashlib
import json
import pathlib
import random
import statistics
import subprocess
import tempfile
import time
import os

import numpy as np

ROOT = pathlib.Path.cwd()

SOURCE = (
    ROOT / "evidence/core-v04-qfevxo3u"
)

root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v06-",
        dir=ROOT / "evidence",
    )
)

N = 262144
ROUNDS = 31
REPEATS = 64

CASES = [
    (
        "mba-add",
        "(x ^ 255ULL) + 2ULL * (x & 255ULL)",
        "x + 255ULL",
    ),
    (
        "mba-or",
        "2ULL * (x | 255ULL) - (x ^ 255ULL)",
        "x + 255ULL",
    ),
]

def run(args, cwd=None):
    return subprocess.run(
        [str(x) for x in args],
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    ).stdout

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=SOURCE,
)

allowed = os.sched_getaffinity(0)
cpu = min(allowed)

os.sched_setaffinity(0, {cpu})

rng = np.random.default_rng(20261204)

inputs = rng.bit_generator.random_raw(N)

inputs[:8] = [
    0, 1, 255, 256,
    65535, 1 << 63,
    (1 << 64)-2,
    (1 << 64)-1,
]

expected = inputs + np.uint64(255)

out_a = np.empty_like(inputs)
out_b = np.empty_like(inputs)

U64P = ctypes.POINTER(ctypes.c_uint64)

def pointer(array):
    return array.ctypes.data_as(U64P)

inp = pointer(inputs)

def build(directory, name, expression, mode):

    c = directory / f"{name}.c"
    so = directory / f"{name}.so"
    asm = directory / f"{name}.s"

    c.write_text(
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "void kernel("
        "const uint64_t *restrict src, "
        "uint64_t *restrict dst, "
        "size_t n) {\n"
        "  for (size_t i=0; i<n; ++i) {\n"
        "    uint64_t x = src[i];\n"
        f"    dst[i] = {expression};\n"
        "  }\n"
        "}\n"
    )

    flags = [
        "-O3",
        "-march=native",
    ]

    if mode == "scalar":
        flags += [
            "-fno-vectorize",
            "-fno-slp-vectorize",
        ]

    run([
        "clang-22", *flags,
        "-shared", "-fPIC",
        c, "-o", so,
    ])

    run([
        "clang-22", *flags,
        "-S", c, "-o", asm,
    ])

    dis = run([
        "llvm-objdump-22",
        "--disassemble-symbols=kernel",
        so,
    ])

    (directory / f"{name}.asm").write_text(dis)

    lib = ctypes.CDLL(str(so))

    fn = lib.kernel

    fn.argtypes = [
        U64P, U64P, ctypes.c_size_t
    ]

    fn.restype = None

    return fn

def check(fn, output):

    fn(inp, pointer(output), N)

    if not np.array_equal(output, expected):
        raise RuntimeError(
            "NATIVE_ARRAY_MISMATCH"
        )

def measure(fn, output):

    dst = pointer(output)

    start = time.perf_counter_ns()

    for _ in range(REPEATS):
        fn(inp, dst, N)

    elapsed = time.perf_counter_ns() - start

    if not np.array_equal(output, expected):
        raise RuntimeError(
            "TIMED_OUTPUT_MISMATCH"
        )

    return elapsed

def interval(values):

    rand = random.Random(20261204)

    medians = sorted(
        statistics.median(
            rand.choices(
                values, k=len(values)
            )
        )
        for _ in range(5000)
    )

    return [
        medians[125],
        medians[4874],
    ]

def paired(a, b):

    samples = []

    for _ in range(4):
        check(a, out_a)
        check(b, out_b)

    for round_id in range(ROUNDS):

        if round_id % 2 == 0:
            ta = measure(a, out_a)
            tb = measure(b, out_b)
        else:
            tb = measure(b, out_b)
            ta = measure(a, out_a)

        samples.append({
            "round": round_id,
            "a_ns": ta,
            "b_ns": tb,
            "speedup": ta/tb,
        })

    ratios = [
        row["speedup"]
        for row in samples
    ]

    return {
        "median_speedup":
            statistics.median(ratios),
        "interval_95": interval(ratios),
        "samples": samples,
        "output_verification": "PASS",
    }

report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.6",
    "scope": "batch kernel experiment",
    "cpu": cpu,
    "array_elements": N,
    "rounds": ROUNDS,
    "repeats_per_round": REPEATS,
    "compiler": run(
        ["clang-22", "--version"]
    ).strip(),
    "cases": [],
    "wins": 0,
    "losses": 0,
    "uncertain": 0,
}

for name, original, candidate in CASES:

    for mode in ("scalar", "simd"):

        directory = root / f"{name}-{mode}"
        directory.mkdir()

        a = build(
            directory,
            "llvm",
            original,
            mode,
        )

        b = build(
            directory,
            "superopt",
            candidate,
            mode,
        )

        check(a, out_a)
        check(b, out_b)

        aa = paired(a, a)
        ab = paired(a, b)

        noise = max(
            abs(x-1)
            for x in aa["interval_95"]
        )

        lower, upper = ab["interval_95"]

        margin = max(noise, 0.02)

        if noise > 0.05:
            verdict = "ABSTAIN_NOISY_HOST"

        elif lower > 1+margin:
            verdict = "WIN"

        elif upper < 1-margin:
            verdict = "LOSS"

        else:
            verdict = "TIE_OR_UNCERTAIN"

        if verdict == "WIN":
            report["wins"] += 1
        elif verdict == "LOSS":
            report["losses"] += 1
        else:
            report["uncertain"] += 1

        data = {
            "case": name,
            "mode": mode,
            "aa": aa,
            "ab": ab,
            "noise": noise,
            "verdict": verdict,
            "target_110": (
                "PASS_BATCH_CASE"
                if verdict == "WIN"
                and lower >= 1.10
                else "NOT_PROVEN"
            ),
        }

        (
            directory / "measurement.json"
        ).write_text(
            json.dumps(data, indent=2)
        )

        summary = {
            "case": name,
            "mode": mode,
            "median_speedup":
                ab["median_speedup"],
            "interval_95":
                ab["interval_95"],
            "noise": noise,
            "verdict": verdict,
            "target_110":
                data["target_110"],
        }

        report["cases"].append(summary)

        print(
            json.dumps(summary, indent=2),
            flush=True,
        )

report["verdict"] = (
    "PASS_BATCH_MEASUREMENT_COMPLETED"
)

report["global_target_110"] = "NOT_PROVEN"

(root / "report.json").write_text(
    json.dumps(report, indent=2)
)

manifest = []

for path in sorted(root.rglob("*")):

    if path.is_file():
        manifest.append(
            f"{sha(path)}  "
            f"{path.relative_to(root)}"
        )

(root / "SHA256SUMS").write_text(
    "\n".join(manifest)+"\n"
)

run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=root,
)

print("\n=== SUPEROPT V0.6 FINAL ===")

print(json.dumps(report, indent=2))

print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:", root)
