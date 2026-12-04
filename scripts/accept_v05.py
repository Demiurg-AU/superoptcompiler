import csv
import hashlib
import io
import json
import pathlib
import random
import statistics
import subprocess
import tempfile

ROOT = pathlib.Path.cwd()

SOURCE = (
    ROOT / "evidence/core-v04-qfevxo3u"
)

ITERATIONS = 10_000_000
ROUNDS = 21

def run(args, cwd=None):
    return subprocess.run(
        [str(a) for a in args],
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
        timeout=300,
    ).stdout

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

if not SOURCE.is_dir():
    raise RuntimeError(
        "V04 evidence not found"
    )

run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=SOURCE,
)

previous = json.loads(
    (SOURCE / "report.json").read_text()
)

if previous["verdict"] != \
        "PASS_CORE_V04_CORRECTNESS":
    raise RuntimeError(
        "V04 acceptance not confirmed"
    )

root = pathlib.Path(
    tempfile.mkdtemp(
        prefix="core-v05-",
        dir=ROOT / "evidence",
    )
)

exe = root / "native_bench"

run([
    "clang-22",
    "-O3",
    "-std=c17",
    "-Wall",
    "-Wextra",
    "-Werror",
    ROOT / "benchmarks/native_bench.c",
    "-ldl",
    "-o",
    exe,
])

def bootstrap_interval(ratios):
    rng = random.Random(20261204)

    estimates = sorted(
        statistics.median(
            rng.choices(
                ratios,
                k=len(ratios),
            )
        )
        for _ in range(5000)
    )

    return [
        estimates[125],
        estimates[4874],
    ]

def measure(a, b, name):
    raw = run([
        exe, a, b,
        ITERATIONS, ROUNDS,
    ])

    (root / f"{name}.csv").write_text(raw)

    rows = list(
        csv.DictReader(
            io.StringIO(raw)
        )
    )

    if len(rows) != ROUNDS:
        raise RuntimeError(
            "Incomplete measurement"
        )

    cpus = {
        row["cpu"] for row in rows
    }

    if len(cpus) != 1:
        raise RuntimeError(
            "CPU migration detected"
        )

    a_times = [
        int(row["a_ns"])
        for row in rows
    ]

    b_times = [
        int(row["b_ns"])
        for row in rows
    ]

    if min(a_times + b_times) <= 0:
        raise RuntimeError(
            "Invalid timing"
        )

    ratios = [
        x / y
        for x, y in zip(a_times, b_times)
    ]

    median = statistics.median(ratios)

    return {
        "median_speedup": median,
        "bootstrap_interval_95":
            bootstrap_interval(ratios),
        "a_ns_per_call":
            statistics.median(a_times)
            / ITERATIONS,
        "b_ns_per_call":
            statistics.median(b_times)
            / ITERATIONS,
        "cpu": next(iter(cpus)),
        "rounds": len(rows),
        "checksum_verification": "PASS",
        "sha256_a": sha(a),
        "sha256_b": sha(b),
    }

report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.5",
    "compiler": run(
        ["clang-22", "--version"]
    ).strip(),
    "host": run(["uname", "-a"]).strip(),
    "source_report_sha256": sha(
        SOURCE / "report.json"
    ),
    "iterations": ITERATIONS,
    "rounds": ROUNDS,
    "measurement":
        "native dependent-call latency",
    "cases": [],
    "wins": 0,
    "ties_or_uncertain": 0,
    "losses": 0,
    "target_110": "NOT_PROVEN",
}

for index, case in enumerate(
    previous["cases"]
):
    if case["comparison"] != "WIN":
        continue

    directory = (
        SOURCE / f"case-{index:02d}"
    )

    a = directory / "llvm.so"
    b = directory / "superopt.so"

    aa = measure(
        a, a, f"case-{index:02d}-AA"
    )

    ab = measure(
        a, b, f"case-{index:02d}-AB"
    )

    noise = max(
        abs(aa["median_speedup"] - 1),
        abs(
            aa["bootstrap_interval_95"][0]
            - 1
        ),
        abs(
            aa["bootstrap_interval_95"][1]
            - 1
        ),
    )

    lower, upper = (
        ab["bootstrap_interval_95"]
    )

    if noise > 0.05:
        verdict = "ABSTAIN_NOISY_HOST"

    elif lower > 1 + max(noise, 0.02):
        verdict = "WIN"
        report["wins"] += 1

    elif upper < 1 - max(noise, 0.02):
        verdict = "LOSS"
        report["losses"] += 1

    else:
        verdict = "TIE_OR_UNCERTAIN"

    if verdict not in ("WIN", "LOSS"):
        report["ties_or_uncertain"] += 1

    item = {
        "expression": case["expression"],
        "source_ir_verification":
            case["verification"],
        "aa_control": aa,
        "ab_measurement": ab,
        "noise_estimate": noise,
        "verdict": verdict,
        "case_target_110": (
            "PASS_MICROBENCHMARK"
            if verdict == "WIN"
            and lower >= 1.10
            else "NOT_PROVEN"
        ),
    }

    report["cases"].append(item)

    print(
        json.dumps(item, indent=2),
        flush=True,
    )

if not report["cases"]:
    raise RuntimeError(
        "No previous IR wins found"
    )

report["verdict"] = (
    "PASS_MEASUREMENT_COMPLETED"
)

(root / "report.json").write_text(
    json.dumps(report, indent=2)
)

manifest = [
    f"{sha(path)}  {path.name}"
    for path in sorted(root.iterdir())
    if path.is_file()
]

(root / "SHA256SUMS").write_text(
    "\n".join(manifest) + "\n"
)

run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=root,
)

print("\n=== SUPEROPT V0.5 FINAL ===")
print(json.dumps(report, indent=2))
print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:", root)
