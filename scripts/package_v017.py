import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig

ROOT = pathlib.Path(os.environ["ROOT"])

DIST = pathlib.Path(os.environ["DIST"])

EVIDENCE = pathlib.Path(
    os.environ["EVIDENCE"]
)

ALIVE = pathlib.Path(os.environ["ALIVE"])

EXPECTED_ALIVE = (
    "e4f8a54d62a2ef4fb0c6136a66e06bcb7ef"
    "0e37b2377d39e2f934cc4fdf8bd83"
)

REPORT = {
    "project":"SuperOptCompiler",
    "version":"0.17",
    "architecture":"standalone",
    "distribution_type":
        "LOCAL_PLATFORM_DEPENDENCY_SNAPSHOT",
    "network_downloads":0,
    "full_memory_formal_proof":
        "NOT_IMPLEMENTED",
    "global_target_110":"NOT_PROVEN",
    "production_release":"HOLD",
}


def save():

    (EVIDENCE/"report.json").write_text(
        json.dumps(REPORT,indent=2)+"\n"
    )


def run(args,cwd=None,env=None):

    result = subprocess.run(
        list(map(str,args)),
        cwd=cwd,
        env=env,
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


def sha(path):

    h = hashlib.sha256()

    with pathlib.Path(path).open("rb") as stream:

        for block in iter(
            lambda:stream.read(1024*1024),
            b"",
        ):

            h.update(block)

    return h.hexdigest()


def copy_verified(source,target):

    source = pathlib.Path(source)

    target = pathlib.Path(target)

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(source,target)

    assert sha(source) == sha(target)

    return sha(target)


try:

    print("=== EXPORT TRACKED SOURCES ===")

    revision = run([
        "git","rev-parse","HEAD"
    ],cwd=ROOT).strip()

    REPORT["source_commit"] = revision

    archive = EVIDENCE/"tracked-source.tar"

    run([
        "git","archive",
        "--format=tar",
        "-o",archive,
        revision,
    ],cwd=ROOT)

    run([
        "tar","-xf",archive,
        "-C",DIST,
    ])

    REPORT["source_archive_sha256"] = sha(
        archive
    )

    print("SOURCE_EXPORT: PASS")

    print("=== PORTABLE TOOLCHAIN ===")

    assert sha(ALIVE) == EXPECTED_ALIVE

    toolchain = DIST/"toolchain"

    alive_target = toolchain/"alive-tv"

    engine_source = (
        ROOT/
        "engine/egraph/target/release/"
        "superopt-egraph"
    )

    engine_target = (
        DIST/
        "engine/egraph/target/release/"
        "superopt-egraph"
    )

    REPORT["alive2_sha256"] = copy_verified(
        ALIVE,alive_target
    )

    REPORT["egraph_sha256"] = copy_verified(
        engine_source,engine_target
    )

    print("TOOLCHAIN_BINARIES: PASS")

    for name,binary in [
        ("alive2",alive_target),
        ("egraph",engine_target),
    ]:

        dependencies = run([
            "ldd",binary
        ])

        (
            EVIDENCE/f"{name}-ldd.txt"
        ).write_text(dependencies)

        if "not found" in dependencies:

            raise RuntimeError(
                "UNRESOLVED_SHARED_LIBRARY:"+name
            )

    print("SHARED_LIBRARY_DEPENDENCIES: PASS")

    print("=== RUNTIME ASSETS ===")

    asset_root = DIST/"runtime/assets"

    policy_source = (
        ROOT/
        "evidence/core-v0131-zLlNfMkl/"
        "dispatch-policy.json"
    )

    policy_target = (
        asset_root/"dispatch-policy.json"
    )

    REPORT["dispatch_policy_sha256"] = (
        copy_verified(
            policy_source,
            policy_target,
        )
    )

    binaries = {}

    for name in [
        "llvm_baseline",
        "superopt_auto",
        "superopt_explicit",
    ]:

        source = (
            ROOT/
            "evidence/core-v013-MD3h2Zfb"
            /name/"kernel.so"
        )

        destination = (
            asset_root/name/"kernel.so"
        )

        binaries[name] = copy_verified(
            source,destination
        )

    REPORT["runtime_binaries"] = binaries

    policy = json.loads(
        policy_target.read_text()
    )

    assert policy["default_backend"] == (
        "llvm_baseline"
    )

    assert (
        policy["default_binary_sha256"]
        == binaries["llvm_baseline"]
    )

    for entry in policy["entries"]:

        assert binaries[
            entry["selected_backend"]
        ] == entry["binary_sha256"]

    print("RUNTIME_ASSETS: PASS")

    print("=== REMOVE HISTORICAL PATH DEPENDENCIES ===")

    dispatch = DIST/"runtime/dispatch.py"

    text = dispatch.read_text()

    replacements = {
        'ROOT/"evidence/core-v013-MD3h2Zfb"':
            'ROOT/"runtime/assets"',
        'ROOT/"evidence/core-v0131-zLlNfMkl"':
            'ROOT/"runtime/assets"',
    }

    for old,new in replacements.items():

        if text.count(old) != 1:

            raise RuntimeError(
                "DISPATCH_ANCHOR_MISMATCH:"+old
            )

        text = text.replace(old,new,1)

    compile(text,str(dispatch),"exec")

    dispatch.write_text(text)

    print("DISPATCH_RELOCATION: PASS")

    environment = '#!/usr/bin/env bash\n\nSUPEROPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"\n\nexport SUPEROPT_ROOT\nexport ALIVE="$SUPEROPT_ROOT/toolchain/alive-tv"\nexport VERSION=21\nexport REVISION=913e1556032ee70a9ebf147b5a0c7e10086b7490\nexport PYTHONPATH="$SUPEROPT_ROOT"\nexport PYTHONNOUSERSITE=1\n\ntest -x "$ALIVE" || return 1\ntest -x "$SUPEROPT_ROOT/.venv/bin/python" || return 1\n\n"$SUPEROPT_ROOT/.venv/bin/python" -c \'\nimport hashlib\nimport pathlib\nimport sys\n\npath = pathlib.Path(sys.argv[1])\n\nexpected = (\n    "e4f8a54d62a2ef4fb0c6136a66e06bcb7ef"\n    "0e37b2377d39e2f934cc4fdf8bd83"\n)\n\nactual = hashlib.sha256(path.read_bytes()).hexdigest()\n\nif actual != expected:\n    raise SystemExit("ALIVE2_INTEGRITY_FAILURE")\n\' "$ALIVE" || return 1\n\nsource "$SUPEROPT_ROOT/.venv/bin/activate"\n'

    (DIST/"scripts/environment.sh").write_text(environment)

    print("PORTABLE_ENVIRONMENT: PASS")

    print("=== INDEPENDENT PYTHON ENVIRONMENT ===")

    # Create a new interpreter environment.
    # Reuse the locally installed dependency files
    # without invoking a package index.

    run([
        sys.executable,
        "-m","venv",
        "--without-pip",
        DIST/".venv",
    ])

    python = DIST/".venv/bin/python"

    local_packages = pathlib.Path(
        sysconfig.get_path("purelib")
    )

    target_packages = pathlib.Path(
        run([
            python,
            "-c",
            "import sysconfig;"
            "print(sysconfig.get_path('purelib'))",
        ]).strip()
    )

    assert local_packages.resolve() != (
        target_packages.resolve()
    )

    shutil.copytree(
        local_packages,
        target_packages,
        dirs_exist_ok=True,
        symlinks=False,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
        ),
    )

    env = os.environ.copy()

    env.pop("PYTHONHOME",None)
    env.pop("PYTHONPATH",None)
    env.pop("VIRTUAL_ENV",None)
    env.pop("ALIVE",None)

    env["PYTHONNOUSERSITE"] = "1"

    env["PATH"] = (
        str(DIST/".venv/bin")
        +":/usr/bin:/bin"
    )

    dependency_check = run([
        python,
        "-m","pip","check",
    ],cwd=DIST,env=env)

    print(dependency_check)

    REPORT["python_dependency_check"] = (
        "PASS"
    )

    packages = run([
        python,
        "-m","pip","freeze",
    ],cwd=DIST,env=env)

    (
        DIST/"installed-dependencies.txt"
    ).write_text(packages)

    print("INDEPENDENT_VENV: PASS")

    print("=== DISTRIBUTION PROVENANCE ===")

    provenance = {
        "source_commit":revision,
        "alive2_revision":
            "913e1556032ee70a9ebf147b5a0c7e10086b7490",
        "alive2_sha256":
            REPORT["alive2_sha256"],
        "egraph_sha256":
            REPORT["egraph_sha256"],
        "dispatch_policy_sha256":
            REPORT["dispatch_policy_sha256"],
        "runtime_binaries":binaries,
        "platform":sys.platform,
        "python_version":sys.version,
        "distribution_type":
            REPORT["distribution_type"],
    }

    (
        DIST/"DISTRIBUTION.json"
    ).write_text(
        json.dumps(
            provenance,indent=2
        )+"\n"
    )

    # The exported distribution is deliberately
    # not a Git repository. Use its provenance
    # record in the CLI status command.

    cli = DIST/"runtime/cli.py"

    text = cli.read_text()

    anchor = "            head = subprocess.check_output("

    start = text.index(anchor)

    end = text.index(
        "            result = {",
        start,
    )

    replacement = '''
            head = json.loads(
                (ROOT/"DISTRIBUTION.json").read_text()
            )["source_commit"]

'''

    text = (
        text[:start]
        +replacement
        +text[end:]
    )

    text = text.replace(
        "SuperOptCompiler 0.14",
        "SuperOptCompiler 0.17",
    )

    text = text.replace(
        '"version":"0.14"',
        '"version":"0.17"',
    )

    compile(text,str(cli),"exec")

    cli.write_text(text)

    print("DISTRIBUTION_PROVENANCE: PASS")

    print("=== EXECUTION OUTSIDE ORIGINAL PROJECT ===")

    assert not (DIST/"evidence").exists()

    assert not (DIST/".git").exists()

    command = DIST/"superoptc"

    command.chmod(0o755)

    version = run([
        command,"--version",
    ],cwd="/tmp",env=env)

    assert "0.17" in version

    print(version.strip())

    status = json.loads(run([
        command,"status",
    ],cwd="/tmp",env=env))

    assert status["commit"] == revision

    print("PORTABLE_STATUS: PASS")

    print("=== PORTABLE COMPILATION ===")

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

    REPORT["routes"] = []

    for name,expression,params,kind in routes:

        directory = EVIDENCE/"portable"/name

        result = json.loads(run([
            command,
            "compile",
            expression,
            "--params",params,
            "--kind",kind,
            "--selection","verified",
            "--output",directory,
        ],cwd="/tmp",env=env))

        assert result["verdict"] == (
            "PASS_CODEGEN"
        )

        native = pathlib.Path(
            result["native_binary"]
        )

        assert sha(native) == (
            result["native_sha256"]
        )

        REPORT["routes"].append({
            "name":name,
            "native_binary":str(native),
            "native_sha256":sha(native),
            "verdict":"PASS",
        })

        print(
            "PORTABLE_CODEGEN:",
            name,
            "PASS",
        )

    print("=== PORTABLE RUNTIME DISPATCH ===")

    for n in [
        0,17,1024,16384,
        262144,1048576,
        4194304,
    ]:

        decision = json.loads(run([
            command,
            "dispatch",
            "--size",n,
        ],cwd="/tmp",env=env))

        binary = pathlib.Path(
            decision["binary"]
        ).resolve()

        assert binary.is_relative_to(
            asset_root.resolve()
        )

        assert sha(binary) == (
            decision["sha256"]
        )

        assert decision["backend"] == (
            "llvm_baseline"
        )

    REPORT["portable_dispatch_checks"] = 7

    print("PORTABLE_RUNTIME_DISPATCH: PASS")

    print("=== INDEPENDENT REGRESSION SUBSET ===")

    test_env = env.copy()

    test_env.update({
        "ALIVE":str(alive_target),
        "VERSION":"21",
        "REVISION":
            "913e1556032ee70a9ebf147b5a0c7e10086b7490",
        "PYTHONPATH":str(DIST),
    })

    selected_tests = [
        "tests/test_core.py",
        "tests/test_v02.py",
        "tests/test_v03.py",
        "tests/test_v04.py",
        "tests/test_v07.py",
        "tests/test_v08.py",
        "tests/test_alive_gate.py",
        "tests/test_contract_v095.py",
        "tests/test_defined_contract.py",
        "tests/test_mlir_v010.py",
        "tests/test_multivar_v011.py",
        "tests/test_array_v012.py",
        "tests/test_polynomial_v013.py",
        "tests/test_integer_width_v0162.py",
    ]

    regression = run([
        python,
        "-m","pytest","-q",
        *selected_tests,
    ],cwd=DIST,env=test_env)

    (
        EVIDENCE/"portable-regression.log"
    ).write_text(regression)

    print(regression)

    REPORT["portable_regression"] = "PASS"

    REPORT["distribution_directory"] = str(
        DIST
    )

    REPORT["verdict"] = (
        "PASS_CORE_V017_LOCAL_DISTRIBUTION"
    )

except Exception as exc:

    REPORT["error"] = repr(exc)

    REPORT["verdict"] = (
        "HOLD_DISTRIBUTION_ACCEPTANCE"
    )

save()

print("\n=== DISTRIBUTION SUMMARY ===")

print(json.dumps(REPORT,indent=2))

raise SystemExit(
    0 if REPORT["verdict"] ==
    "PASS_CORE_V017_LOCAL_DISTRIBUTION"
    else 3
)
