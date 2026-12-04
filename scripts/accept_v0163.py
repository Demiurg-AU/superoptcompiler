import ctypes
import hashlib
import json
import math
import os
import pathlib
import random
import statistics
import subprocess
import time

BASE = pathlib.Path(os.environ["BASELINE"])
OUT = pathlib.Path(os.environ["EVIDENCE"])

previous = json.loads(
    (BASE/"report.json").read_text()
)

corpus = json.loads(
    (BASE/"external-corpus.json").read_text()
)

assert previous["verdict"] == (
    "PASS_CORE_V0162_EXTERNAL_INTEGER"
)

assert len(corpus) == 15
assert len(previous["cases"]) == 15

TYPES = {
    8:ctypes.c_uint8,
    16:ctypes.c_uint16,
    32:ctypes.c_uint32,
    64:ctypes.c_uint64,
}

ROUNDS = 31
BOOTSTRAP = 5000
TARGET_NS = 20_000_000
MAX_REPEATS = 16_000_000

CPU = min(os.sched_getaffinity(0))

os.sched_setaffinity(0,{CPU})


def run(args):

    result = subprocess.run(
        list(map(str,args)),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    return result.stdout


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_kernel(path,width,arity):

    library = ctypes.CDLL(
        str(path.resolve())
    )

    function = library.superopt

    function.argtypes = [
        TYPES[width]
    ]*arity

    function.restype = TYPES[width]

    return library,function


def machine_code(path,directory,name):

    assembly = run([
        "llvm-objdump-22",
        "--disassemble-symbols=superopt",
        path,
    ])

    (directory/f"{name}.asm").write_text(
        assembly
    )

    raw = directory/f"{name}.text.bin"

    run([
        "objcopy",
        "--dump-section",
        f".text={raw}",
        path,
        directory/f"{name}.copy.so",
    ])

    return {
        "text_bytes":raw.stat().st_size,
        "text_sha256":sha(raw),
        "binary_sha256":sha(path),
    }


def create_driver(directory,width,arity):

    typ = f"uint{width}_t"

    signature = ",".join(
        [typ]*arity
    )

    arguments = ",".join(
        ["v","y","z"][:arity]
    )

    code = f"""
#include <stdint.h>

typedef {typ} (*kernel_t)({signature});

uint64_t benchmark(
    kernel_t fn,
    uint64_t count,
    uint64_t seed
) {{
    {typ} v = ({typ})seed;
    {typ} y = ({typ})(seed ^ 0x12345678ULL);
    {typ} z = ({typ})(seed ^ 0x87654321ULL);

    for (uint64_t i=0; i<count; ++i) {{
        v = fn({arguments});
        y = ({typ})(y + 17u);
        z = ({typ})(z ^ y);
    }}

    return (uint64_t)v
         ^ (uint64_t)y
         ^ (uint64_t)z;
}}
"""

    source = directory/"driver.c"

    binary = directory/"driver.so"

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

    library = ctypes.CDLL(
        str(binary)
    )

    benchmark = library.benchmark

    benchmark.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]

    benchmark.restype = ctypes.c_uint64

    return library,benchmark


def measure(fn,n,seed):

    start = time.perf_counter_ns()

    checksum = fn(n,seed)

    elapsed = time.perf_counter_ns()-start

    return elapsed,checksum


def calibrate(fn):

    n = 100000

    while True:

        elapsed,_ = measure(
            fn,n,1234567
        )

        if (
            elapsed >= TARGET_NS
            or n >= MAX_REPEATS
        ):

            return n

        n = min(
            n*2,MAX_REPEATS
        )


def paired(a,b,n,seed):

    rng = random.Random(seed)

    orders = (
        [True]*(ROUNDS//2)
        +[False]*(ROUNDS-ROUNDS//2)
    )

    rng.shuffle(orders)

    rows = []

    for order in orders:

        value = rng.getrandbits(64)

        if order:

            ta,ca = measure(a,n,value)
            tb,cb = measure(b,n,value)

        else:

            tb,cb = measure(b,n,value)
            ta,ca = measure(a,n,value)

        if ca != cb:

            raise RuntimeError(
                "TIMED_CHECKSUM_MISMATCH"
            )

        rows.append({
            "a_ns":ta,
            "b_ns":tb,
            "ratio":ta/tb,
            "seed":value,
            "order":"AB" if order else "BA",
        })

    ratios = [
        row["ratio"]
        for row in rows
    ]

    medians = sorted(
        statistics.median(
            rng.choices(
                ratios,k=len(ratios)
            )
        )
        for _ in range(BOOTSTRAP)
    )

    return {
        "median":statistics.median(ratios),
        "interval_95":[
            medians[125],
            medians[4874],
        ],
        "samples":rows,
    }


def classify(result,noise):

    if noise > 0.05:

        return "ABSTAIN_NOISE"

    low,high = result["interval_95"]

    margin = max(
        0.02,noise
    )

    if low > 1+margin:

        return "WIN"

    if high < 1/(1+margin):

        return "LOSS"

    return "TIE_OR_UNCERTAIN"


report = {
    "project":"SuperOptCompiler",
    "version":"0.16.3",
    "architecture":"standalone",
    "cpu":CPU,
    "baseline_sha256":sha(
        BASE/"report.json"
    ),
    "source_commit":run([
        "git","rev-parse","HEAD"
    ]).strip(),
    "cases":[],
    "wins":0,
    "losses":0,
    "ties_or_uncertain":0,
    "noise_abstentions":0,
    "identical_text_sections":0,
    "local_110_cases":0,
    "failed":0,
    "timed_native_calls":0,
    "global_target_110":"NOT_PROVEN",
    "production_release":"HOLD",
}


def save():

    (OUT/"report.json").write_text(
        json.dumps(
            report,indent=2
        )+"\n"
    )


(OUT/"cpu.txt").write_text(
    run(["lscpu"])
)

(OUT/"clang.txt").write_text(
    run(["clang-22","--version"])
)

print("=== EXTERNAL PERFORMANCE AUDIT ===")

for index,case in enumerate(corpus):

    directory = OUT/f"case-{index:02d}"

    directory.mkdir()

    width = case["width"]

    arity = len(case["parameters"])

    old = previous["cases"][index]

    item = {
        "id":index,
        "width":width,
        "arity":arity,
        "expression":case["expression"],
        "function":case["function"],
        "source_file":case["source_file"],
        "verdict":"HOLD",
    }

    try:

        assert old["id"] == index

        assert old["verdict"] == "PASS"

        assert old["expression"] == (
            case["expression"]
        )

        assert old["width"] == width

        source = BASE/f"case-{index:02d}"

        reference = source/"reference.so"

        candidate = source/"candidate.so"

        assert sha(reference) == (
            old["reference_sha256"]
        )

        assert sha(candidate) == (
            old["candidate_sha256"]
        )

        ma = machine_code(
            reference,directory,"reference"
        )

        mb = machine_code(
            candidate,directory,"candidate"
        )

        same_text = (
            ma["text_sha256"]
            == mb["text_sha256"]
        )

        item["machine_code"] = {
            "reference":ma,
            "candidate":mb,
            "identical_text":same_text,
        }

        if same_text:

            report[
                "identical_text_sections"
            ] += 1

        lib_a,fn_a = load_kernel(
            reference,width,arity
        )

        lib_b,fn_b = load_kernel(
            candidate,width,arity
        )

        driver_lib,driver = create_driver(
            directory,width,arity
        )

        pointer_a = ctypes.cast(
            fn_a,ctypes.c_void_p
        )

        pointer_b = ctypes.cast(
            fn_b,ctypes.c_void_p
        )

        def a(n,seed):
            return driver(
                pointer_a,n,seed
            )

        def b(n,seed):
            return driver(
                pointer_b,n,seed
            )

        # Validate identical execution before timing.

        for seed in [
            0,1,255,
            (1 << width)-1,
            123456789,
        ]:

            assert a(10000,seed) == (
                b(10000,seed)
            )

        for _ in range(4):

            a(100000,123)
            b(100000,123)

        n = calibrate(a)

        aa = paired(
            a,a,n,20261204+index
        )

        ab = paired(
            a,b,n,20261205+index
        )

        report["timed_native_calls"] += (
            4*ROUNDS*n
        )

        noise = max(
            abs(aa["median"]-1),
            *[
                abs(v-1)
                for v in aa["interval_95"]
            ],
        )

        verdict = classify(
            ab,noise
        )

        item["raw_measurement_verdict"] = verdict

        # Identical .text sections cannot be
        # credited as a code-generation speedup.

        if (
            same_text
            and verdict == "WIN"
        ):

            verdict = "TIE_OR_UNCERTAIN"

        key = {
            "WIN":"wins",
            "LOSS":"losses",
            "ABSTAIN_NOISE":"noise_abstentions",
            "TIE_OR_UNCERTAIN":"ties_or_uncertain",
        }[verdict]

        report[key] += 1

        local_110 = (
            verdict == "WIN"
            and ab["interval_95"][0] >= 1.10
            and not same_text
        )

        if local_110:

            report["local_110_cases"] += 1

        item.update({
            "measurement":{
                "AA":aa,
                "AB":ab,
                "noise":noise,
                "repeats":n,
            },
            "performance":verdict,
            "target_110":(
                "PASS_LOCAL_CASE"
                if local_110
                else "NOT_PROVEN"
            ),
            "selected_backend":(
                "candidate"
                if verdict == "WIN"
                else "reference"
            ),
            "verdict":"PASS",
        })

        print(json.dumps({
            "case":index,
            "width":width,
            "expression":case["expression"],
            "identical_text":same_text,
            "speedup":ab["median"],
            "interval_95":ab["interval_95"],
            "noise":noise,
            "performance":verdict,
            "selected":item["selected_backend"],
        }),flush=True)

    except Exception as exc:

        item["error"] = str(exc)

        item["verdict"] = "HOLD"

        report["failed"] += 1

        print(
            json.dumps(item),
            flush=True,
        )

    report["cases"].append(item)

    save()


valid = [
    item for item in report["cases"]
    if item["verdict"] == "PASS"
    and item["performance"] != "ABSTAIN_NOISE"
]

if valid:

    report["descriptive_geomean_speedup"] = (
        math.exp(
            statistics.mean(
                math.log(
                    item["measurement"]["AB"]["median"]
                )
                for item in valid
            )
        )
    )

else:

    report["descriptive_geomean_speedup"] = None

report["geomean_case_count"] = len(valid)

report["performance_gate"] = (
    "FAIL_REGRESSION"
    if report["losses"]
    else "PASS_LOCAL_WIN"
    if report["wins"]
    else "NOT_PROVEN"
)

report["verdict"] = (
    "PASS_CORE_V0163_EXTERNAL_PERFORMANCE_AUDIT"
    if report["failed"] == 0
    and len(report["cases"]) == 15
    else "HOLD_EXTERNAL_PERFORMANCE_REVIEW"
)

save()

print("\n=== EXTERNAL PERFORMANCE SUMMARY ===")

for key in [
    "identical_text_sections",
    "wins",
    "losses",
    "ties_or_uncertain",
    "noise_abstentions",
    "local_110_cases",
    "timed_native_calls",
    "descriptive_geomean_speedup",
    "geomean_case_count",
    "failed",
    "performance_gate",
    "global_target_110",
    "verdict",
]:

    print(key+":",report[key])

raise SystemExit(
    0 if report["failed"] == 0
    else 3
)
