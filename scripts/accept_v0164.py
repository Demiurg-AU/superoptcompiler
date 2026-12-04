import hashlib
import json
import os
import pathlib
import signal
import subprocess

import numpy as np

from frontend.vector_i32 import prepare

from frontend.array_compiler import ArrayKernel

ROOT = pathlib.Path.cwd()

OUT = pathlib.Path(os.environ["EVIDENCE"])

BASE = pathlib.Path(os.environ["BASELINE"])

DRIVER = OUT/"memory-guard"

SOURCE = ROOT/"benchmarks/memory_guard.c"

report = {
    "project":"SuperOptCompiler",
    "version":"0.16.4",
    "architecture":"standalone",
    "guard_canaries":[],
    "native_memory_checks":[],
    "wrapper_contract_checks":[],
    "failures":0,
    "full_memory_formal_proof":"NOT_IMPLEMENTED",
    "global_target_110":"NOT_PROVEN",
    "production_release":"HOLD",
}


def save():

    (OUT/"report.json").write_text(
        json.dumps(report,indent=2)+"\n"
    )


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def execute(args,timeout=60):

    try:

        result = subprocess.run(
            list(map(str,args)),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        return {
            "exit_code":result.returncode,
            "stdout":result.stdout,
            "stderr":result.stderr,
        }

    except subprocess.TimeoutExpired:

        return {
            "exit_code":None,
            "stderr":"TIMEOUT",
        }


print("=== BUILD MEMORY TEST DRIVER ===")

subprocess.run([
    "clang-22",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    SOURCE,
    "-ldl",
    "-o",DRIVER,
],check=True)

print("MEMORY_DRIVER_BUILD: PASS")


print("=== GUARD PAGE NEGATIVE CANARIES ===")

for mode in [
    "read_oob",
    "write_oob",
    "readonly_write",
    "read_before",
]:

    result = execute([
        DRIVER,"canary",mode
    ])

    matched = (
        result["exit_code"]
        in {
            -signal.SIGSEGV,
            -signal.SIGBUS,
        }
    )

    item = {
        "name":mode,
        "expected":"MEMORY_FAULT",
        "matched":matched,
        "result":result,
    }

    report["guard_canaries"].append(item)

    print(json.dumps(item))

    if not matched:
        report["failures"] += 1

save()

if report["failures"]:

    report["verdict"] = "FAIL_GUARD_CANARY"

    save()

    raise SystemExit(3)


print("=== EXISTING KERNEL INTEGRITY ===")

libraries = {}

for name,mode in [
    ("array","array64"),
    ("vector","vector32"),
]:

    old = json.loads(
        (BASE/name/"report.json").read_text()
    )

    assert old["verdict"] == "PASS_CODEGEN"

    binary = pathlib.Path(
        old["native_binary"]
    )

    assert binary.is_file()

    assert sha(binary) == old["native_sha256"]

    libraries[mode] = binary

    print(
        mode,
        "SHA256: PASS",
        binary,
    )


# Test both boundaries independently:
# start of accessible page and end of it.

sizes = sorted(set([
    *range(0,40),
    63,64,65,
    127,128,129,
    255,256,257,
    511,512,513,
    1023,1024,1025,
    2047,2048,2049,
    4095,4096,4097,
    65535,65536,65537,
    1000000,
]))

print("=== GUARDED NATIVE EXECUTION ===")

for mode,binary in libraries.items():

    for n in sizes:

        for alignment in ["left","right"]:

            result = execute([
                DRIVER,
                binary,
                mode,
                n,
                alignment,
            ])

            passed = (
                result["exit_code"] == 0
                and result.get(
                    "stdout",""
                ).startswith("PASS ")
            )

            item = {
                "mode":mode,
                "size":n,
                "alignment":alignment,
                "verdict":(
                    "PASS"
                    if passed else "FAIL"
                ),
                "result":result,
            }

            report[
                "native_memory_checks"
            ].append(item)

            if not passed:

                report["failures"] += 1

                print(
                    json.dumps(item),
                    flush=True,
                )

            save()

    print(
        mode,
        "GUARD_CHECKS_COMPLETED:",
        len(sizes)*2,
        flush=True,
    )


print("=== PUBLIC WRAPPER CONTRACTS ===")


def must_reject(name,fn):

    try:

        fn()

    except (ValueError,TypeError) as exc:

        item = {
            "name":name,
            "verdict":"PASS",
            "exception":str(exc),
        }

    except Exception as exc:

        item = {
            "name":name,
            "verdict":"HOLD",
            "exception":repr(exc),
        }

        report["failures"] += 1

    else:

        item = {
            "name":name,
            "verdict":"FAIL",
            "reason":"INVALID_INPUT_ACCEPTED",
        }

        report["failures"] += 1

    report[
        "wrapper_contract_checks"
    ].append(item)

    print(json.dumps(item))


for mode,dtype in [
    ("array64",np.uint64),
    ("vector32",np.uint32),
]:

    binary = libraries[mode]

    if mode == "array64":

        kernel = ArrayKernel(binary,3)

        def prepare_call(inputs,out):

            return kernel.prepare(
                inputs,out
            )

    else:

        def prepare_call(inputs,out):

            return prepare(
                binary,inputs,out
            )

    n = 32

    x = np.arange(n,dtype=dtype)
    y = np.arange(n,dtype=dtype)+3
    z = np.arange(n,dtype=dtype)+7

    out = np.empty(n,dtype=dtype)

    read_only = out.copy()
    read_only.flags.writeable = False

    wrong_dtype = (
        np.uint32
        if dtype == np.uint64
        else np.uint64
    )

    tests = [
        (
            "length_mismatch",
            lambda:prepare_call(
                (x[:-1],y,z),out
            ),
        ),
        (
            "wrong_dtype",
            lambda:prepare_call(
                (x.astype(wrong_dtype),y,z),
                out,
            ),
        ),
        (
            "wrong_rank",
            lambda:prepare_call(
                (x.reshape(4,8),y,z),
                out,
            ),
        ),
        (
            "strided_input",
            lambda:prepare_call(
                (
                    np.arange(
                        n*2,dtype=dtype
                    )[::2],
                    y,z,
                ),
                out,
            ),
        ),
        (
            "readonly_output",
            lambda:prepare_call(
                (x,y,z),read_only
            ),
        ),
        (
            "output_alias",
            lambda:prepare_call(
                (x,y,z),x
            ),
        ),
        (
            "missing_input",
            lambda:prepare_call(
                (x,y),out
            ),
        ),
    ]

    for name,fn in tests:

        must_reject(
            mode+":"+name,
            fn,
        )

    save()


report["native_checks_total"] = len(
    report["native_memory_checks"]
)

report["native_checks_passed"] = sum(
    item["verdict"] == "PASS"
    for item in report["native_memory_checks"]
)

report["canaries_passed"] = sum(
    item["matched"]
    for item in report["guard_canaries"]
)

report["wrapper_checks_passed"] = sum(
    item["verdict"] == "PASS"
    for item in report["wrapper_contract_checks"]
)

report["native_elements_checked"] = sum(
    item["size"]
    for item in report["native_memory_checks"]
    if item["verdict"] == "PASS"
)

report["verdict"] = (
    "PASS_CORE_V0164_GUARDED_MEMORY"
    if (
        report["failures"] == 0
        and report["canaries_passed"] == 4
        and report["wrapper_checks_passed"] == 14
        and report["native_checks_passed"]
            == len(sizes)*4
    )
    else "HOLD_MEMORY_SAFETY"
)

save()

print("\n=== MEMORY ACCEPTANCE SUMMARY ===")

for key in [
    "native_checks_total",
    "native_checks_passed",
    "native_elements_checked",
    "canaries_passed",
    "wrapper_checks_passed",
    "failures",
    "full_memory_formal_proof",
    "verdict",
]:

    print(key+":",report[key])

raise SystemExit(
    0 if report["verdict"] ==
    "PASS_CORE_V0164_GUARDED_MEMORY"
    else 3
)
