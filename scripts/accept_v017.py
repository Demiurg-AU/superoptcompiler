import ctypes
import hashlib
import json
import os
import pathlib
import random
import subprocess
import traceback

import numpy as np

ROOT = pathlib.Path(os.environ["ROOT"])

DIST = pathlib.Path(os.environ["DIST"])

OUT = pathlib.Path(os.environ["EVIDENCE"])

COMMAND = DIST/"superoptc"

PYTHON = DIST/".venv/bin/python"

MASK = (1 << 64)-1

report = {
    "project":"SuperOptCompiler",
    "version":"0.17",
    "distribution_type":
        "LOCAL_PLATFORM_DEPENDENCY_SNAPSHOT",
    "distribution":str(DIST),
    "routes":[],
    "dispatch_checks":[],
    "native_checks":[],
    "global_target_110":"NOT_PROVEN",
    "full_memory_formal_proof":"NOT_IMPLEMENTED",
    "production_release":"HOLD",
}

env = os.environ.copy()

for key in [
    "ALIVE",
    "PYTHONHOME",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "SUPEROPT_ROOT",
]:
    env.pop(key,None)

env["PATH"] = "/usr/bin:/bin"

env["PYTHONNOUSERSITE"] = "1"


def sha(path):

    return hashlib.sha256(
        pathlib.Path(path).read_bytes()
    ).hexdigest()


def save():

    (OUT/"report.json").write_text(
        json.dumps(report,indent=2)+"\n"
    )


def run(args,cwd="/tmp",environment=None):

    result = subprocess.run(
        list(map(str,args)),
        cwd=cwd,
        env=env if environment is None else environment,
        capture_output=True,
        text=True,
        timeout=600,
    )

    if result.returncode:

        raise RuntimeError(
            "COMMAND_FAILED:"
            +repr(list(map(str,args)))
            +"\n"+result.stdout
            +"\n"+result.stderr
        )

    return result.stdout


try:

    print("=== DISTRIBUTION INTEGRITY ===")

    provenance = json.loads(
        (DIST/"DISTRIBUTION.json").read_text()
    )

    assert not (DIST/".git").exists()
    assert not (DIST/"evidence").exists()

    assert sha(
        DIST/"toolchain/alive-tv"
    ) == provenance["alive2_sha256"]

    assert sha(
        DIST/"engine/egraph/target/release/"
        "superopt-egraph"
    ) == provenance["egraph_sha256"]

    assets = DIST/"runtime/assets"

    assert sha(
        assets/"dispatch-policy.json"
    ) == provenance["dispatch_policy_sha256"]

    for name,digest in provenance[
        "runtime_binaries"
    ].items():

        assert sha(
            assets/name/"kernel.so"
        ) == digest

    print("DISTRIBUTION_INTEGRITY: PASS")

    print("=== PORTABLE CLI ===")

    version = run([
        COMMAND,"--version",
    ])

    assert "0.17" in version

    status = json.loads(run([
        COMMAND,"status",
    ]))

    assert status["commit"] == provenance[
        "source_commit"
    ]

    report["cli_status"] = status

    print("PORTABLE_CLI: PASS")

    print("=== PORTABLE CODE GENERATION ===")

    routes = [
        (
            "scalar",
            "2*(x|255)-(x^255)",
            "x",
            "scalar",
        ),
        (
            "multivar",
            "x*y+x*z",
            "x,y,z",
            "scalar",
        ),
        (
            "array",
            "x+y*z",
            "x,y,z",
            "array",
        ),
        (
            "vector",
            "x*y+x*z-(y+z)*(x-1)",
            "x,y,z",
            "vector",
        ),
    ]

    results = {}

    for name,expression,params,kind in routes:

        result = json.loads(run([
            COMMAND,
            "compile",
            expression,
            "--params",params,
            "--kind",kind,
            "--selection","verified",
            "--output",OUT/"portable"/name,
        ]))

        assert result["verdict"] == "PASS_CODEGEN"

        binary = pathlib.Path(
            result["native_binary"]
        )

        assert sha(binary) == result["native_sha256"]

        results[name] = result

        report["routes"].append({
            "name":name,
            "binary":str(binary),
            "sha256":sha(binary),
            "verdict":"PASS",
        })

        print(
            "PORTABLE_CODEGEN:",
            name,
            "PASS",
            flush=True,
        )

        save()

    print("=== PORTABLE NATIVE EXECUTION ===")

    rng = random.Random(20261204)

    for name,arity in [
        ("scalar",1),
        ("multivar",3),
    ]:

        library = ctypes.CDLL(
            results[name]["native_binary"]
        )

        function = library.superopt

        function.argtypes = [
            ctypes.c_uint64
        ]*arity

        function.restype = ctypes.c_uint64

        for _ in range(10000):

            values = tuple(
                rng.getrandbits(64)
                for _ in range(arity)
            )

            if name == "scalar":

                x = values[0]

                expected = (
                    2*(x|255)-(x^255)
                )&MASK

            else:

                x,y,z = values

                expected = (
                    x*y+x*z
                )&MASK

            actual = function(*values)

            assert actual == expected, (
                name,values,actual,expected
            )

        report["native_checks"].append({
            "name":name,
            "inputs":10000,
            "verdict":"PASS",
        })

        print(
            "PORTABLE_NATIVE:",
            name,
            "PASS",
        )

    print("=== PORTABLE ARRAY AND VECTOR EXECUTION ===")

    # Run array/vector verification using ONLY
    # the distribution interpreter and modules.

    native_script = OUT/"portable-native-check.py"

    native_script.write_text(r'''
import json
import pathlib
import sys

import numpy as np

from frontend.array_compiler import ArrayKernel
from frontend.vector_i32 import prepare

root = pathlib.Path(sys.argv[1])

array_report = json.loads(
    (root/"portable/array/report.json").read_text()
)

vector_report = json.loads(
    (root/"portable/vector/report.json").read_text()
)

array_kernel = ArrayKernel(
    pathlib.Path(array_report["native_binary"]),
    3,
)

rng = np.random.default_rng(20261204)

sizes = [
    0,1,7,8,9,15,16,17,
    31,32,33,1024,10009,
]

checks = []

for mode,dtype in [
    ("array",np.uint64),
    ("vector",np.uint32),
]:

    for n in sizes:

        x = rng.integers(
            0,np.iinfo(dtype).max,
            size=n,dtype=dtype,
            endpoint=True,
        )

        y = rng.integers(
            0,np.iinfo(dtype).max,
            size=n,dtype=dtype,
            endpoint=True,
        )

        z = rng.integers(
            0,np.iinfo(dtype).max,
            size=n,dtype=dtype,
            endpoint=True,
        )

        output = np.empty(n,dtype=dtype)

        if mode == "array":

            array_kernel(
                (x,y,z),output
            )

            expected = x+y*z

        else:

            fn = prepare(
                pathlib.Path(vector_report["native_binary"]),
                (x,y,z),output,
            )

            fn()

            expected = y+z

        assert np.array_equal(
            output,expected
        ),(mode,n)

        checks.append({
            "mode":mode,
            "size":n,
            "verdict":"PASS",
        })

print(json.dumps(checks))
''')

    portable_env = env.copy()

    portable_env["PYTHONPATH"] = str(DIST)

    checks = json.loads(run([
        PYTHON,
        native_script,
        OUT,
    ],environment=portable_env))

    assert len(checks) == 26

    report["array_vector_checks"] = checks

    print("ARRAY_VECTOR_NATIVE: 26/26 PASS")

    print("=== PORTABLE RUNTIME DISPATCH ===")

    for n in [
        0,17,1024,16384,
        262144,1048576,
        4194304,
    ]:

        decision = json.loads(run([
            COMMAND,
            "dispatch",
            "--size",n,
        ]))

        binary = pathlib.Path(
            decision["binary"]
        ).resolve()

        assert binary.is_relative_to(
            assets.resolve()
        )

        assert sha(binary) == decision["sha256"]

        assert decision["backend"] == "llvm_baseline"

        report["dispatch_checks"].append({
            "size":n,
            "backend":decision["backend"],
            "verdict":"PASS",
        })

    print("PORTABLE_DISPATCH: 7/7 PASS")

    print("=== PORTABLE REGRESSION ===")

    test_env = portable_env.copy()

    test_env.update({
        "ALIVE":str(DIST/"toolchain/alive-tv"),
        "VERSION":"21",
        "REVISION":
            "913e1556032ee70a9ebf147b5a0c7e10086b7490",
    })

    # The original CLI tests are version-specific.
    # Run all other actual test files, discovered
    # from the exported tree, not guessed names.

    tests = sorted(
        p for p in (DIST/"tests").glob("test_*.py")
        if p.name != "test_cli_v014.py"
    )

    assert tests

    report["regression_test_files"] = [
        p.name for p in tests
    ]

    report["excluded_test_files"] = [
        {
            "file":"test_cli_v014.py",
            "reason":"ORIGINAL_VERSION_AND_LAYOUT_CONTRACT",
        },
    ]

    regression = run([
        PYTHON,
        "-m","pytest","-q",
        *tests,
    ],cwd=DIST,environment=test_env)

    (OUT/"portable-regression.log").write_text(
        regression
    )

    print(regression)

    report["portable_regression"] = "PASS"

    print("=== DEPENDENCY CONSISTENCY ===")

    print(run([
        PYTHON,
        "-m","pip","check",
    ]))

    report["dependency_check"] = "PASS"

    report["verdict"] = (
        "PASS_CORE_V017_LOCAL_DISTRIBUTION"
    )

except Exception as exc:

    report["error"] = repr(exc)

    report["traceback"] = traceback.format_exc()

    report["verdict"] = (
        "HOLD_DISTRIBUTION_ACCEPTANCE"
    )

save()

print("\n=== DISTRIBUTION SUMMARY ===")

print(json.dumps(report,indent=2))

raise SystemExit(
    0 if report["verdict"] ==
    "PASS_CORE_V017_LOCAL_DISTRIBUTION"
    else 3
)
