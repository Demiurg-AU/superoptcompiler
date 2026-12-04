import ast
import os
import json
import hashlib
import pathlib
import subprocess

from superopt import parse, emit_llvm
from verifier.contract import defined_input_contract
from verifier.alive_gate import verify_alive

root = pathlib.Path(os.environ["EVIDENCE"])

baseline = pathlib.Path(
    "evidence/core-v08-93deiznu"
)

subprocess.run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=baseline,
    check=True,
    stdout=subprocess.DEVNULL,
)

previous = json.loads(
    (baseline/"report.json").read_text()
)

assert previous["verdict"] == \
    "PASS_CORE_V08_CORRECTNESS"

def expr(text):
    return parse(ast.parse(text, mode="eval"))

def tree(value):
    if isinstance(value, list):
        return tuple(tree(x) for x in value)
    return value

def check(name, a, b, expected, normalize=True):

    directory = root/name

    directory.mkdir(
        parents=True, exist_ok=True
    )

    (directory/"original-source.ll").write_text(a)
    (directory/"original-target.ll").write_text(b)

    if normalize:
        a = defined_input_contract(a)
        b = defined_input_contract(b)

    for label, ir in [
        ("source", a),
        ("target", b),
    ]:
        path = directory/f"{label}.ll"
        path.write_text(ir)

        subprocess.run(
            [
                "opt-22",
                "-passes=verify",
                "-disable-output",
                str(path),
            ],
            check=True,
            timeout=30,
        )

    result = verify_alive(a, b, directory)

    result["name"] = name
    result["expected"] = expected
    result["matched"] = (
        result["verdict"] == expected
    )

    print(json.dumps(result), flush=True)

    if not result["matched"]:
        log = directory/"alive-tv.log"
        if log.exists():
            print(log.read_text())

    return result

def raw(argument, value):
    return (
        'target triple = "x86_64-pc-linux-gnu"\n\n'
        f'define i64 @superopt({argument}) {{\n'
        'entry:\n'
        f'  ret i64 {value}\n'
        '}\n'
    )

report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.9.6",
    "contract": "defined uint64",
    "alive2_revision": os.environ["REVISION"],
    "alive2_llvm_version": os.environ["VERSION"],
    "alive2_binary_sha256": hashlib.sha256(
        pathlib.Path(os.environ["ALIVE"]).read_bytes()
    ).hexdigest(),
    "canaries": [],
    "translations": [],
    "hardware_comparison": {
        "WIN": 0, "TIE": 0, "LOSS": 0
    },
    "global_target_110": "NOT_PROVEN",
}

canaries = [
    ("identity", "x+0", "x", "PASS"),
    (
        "overflow",
        "x*18446744073709551615+x",
        "0",
        "PASS",
    ),
    ("wrong_add", "x+1", "x", "FAIL"),
    ("wrong_mask", "x&255", "x", "FAIL"),
    ("wrong_mul", "x*2", "x*3", "FAIL"),
    ("wrong_constant", "0", "1", "FAIL"),
]

for name, a, b, expected in canaries:

    report["canaries"].append(
        check(
            "canaries/"+name,
            emit_llvm(expr(a)),
            emit_llvm(expr(b)),
            expected,
        )
    )

defined = raw("i64 noundef %x", "%x")

for name, a, b in [
    (
        "strengthened_precondition",
        raw("i64 %x", "%x"),
        defined,
    ),
    (
        "introduced_poison",
        defined,
        raw("i64 noundef %x", "poison"),
    ),
    (
        "introduced_undef",
        defined,
        raw("i64 noundef %x", "undef"),
    ),
]:

    report["canaries"].append(
        check(
            "semantic/"+name,
            a, b, "FAIL",
            normalize=False,
        )
    )

canaries_ok = all(
    c["matched"]
    for c in report["canaries"]
)

def rank(metrics):
    return (
        metrics["estimated_throughput_cycles"],
        metrics["estimated_uops"],
        metrics["code_bytes"],
    )

if canaries_ok:

    for index, item in enumerate(previous["cases"]):

        source = emit_llvm(
            expr(item["expression"])
        )

        candidate = (
            baseline
            / f"case-{index:02d}"
            / "candidate.ll"
        ).read_text()

        regenerated = emit_llvm(
            tree(item["candidate"])
        )

        assert (
            defined_input_contract(candidate)
            == defined_input_contract(regenerated)
        ), "CANDIDATE_EVIDENCE_MISMATCH"

        for direction, a, b in [
            ("forward", source, candidate),
            ("reverse", candidate, source),
        ]:

            result = check(
                f"case-{index:02d}/{direction}",
                a, b, "PASS",
            )

            report["translations"].append(result)

        a = rank(item["baseline_machine"])
        b = rank(item["selected_machine"])

        verdict = (
            "WIN" if b < a
            else "LOSS" if b > a
            else "TIE"
        )

        report["hardware_comparison"][verdict] += 1

report["canaries_passed"] = sum(
    c["matched"] for c in report["canaries"]
)

report["translation_checks"] = len(
    report["translations"]
)

for verdict in ("PASS", "FAIL", "ABSTAIN"):

    report["translation_"+verdict.lower()] = sum(
        r["verdict"] == verdict
        for r in report["translations"]
    )

if not canaries_ok:
    verdict = "FAIL_CANARY_GATE"

elif report["translation_fail"]:
    verdict = "FAIL_TRANSLATION_VALIDATION"

elif report["translation_pass"] != 20:
    verdict = "ABSTAIN_TRANSLATION_VALIDATION"

else:
    verdict = "PASS_CORE_V096_ALIVE2"

report["verdict"] = verdict

(root/"report.json").write_text(
    json.dumps(report, indent=2)
)

manifest = []

for file in sorted(root.rglob("*")):

    if file.is_file() and file.name != "SHA256SUMS":

        digest = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()

        manifest.append(
            f"{digest}  {file.relative_to(root)}"
        )

(root/"SHA256SUMS").write_text(
    "\n".join(manifest)+"\n"
)

subprocess.run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=root,
    check=True,
    stdout=subprocess.DEVNULL,
)

print("\n=== FINAL ACCEPTANCE SUMMARY ===")

for key in [
    "canaries_passed",
    "translation_checks",
    "translation_pass",
    "translation_fail",
    "translation_abstain",
    "hardware_comparison",
    "verdict",
]:
    print(f"{key}: {report[key]}")

print("EVIDENCE_HASH_CHECK: PASS")

raise SystemExit(
    0 if verdict == "PASS_CORE_V096_ALIVE2"
    else 3
)
