import ast
import hashlib
import json
import os
import pathlib
import subprocess

from superopt import parse, emit_llvm
from verifier.alive_gate import verify_alive

root = pathlib.Path(os.environ["EVIDENCE"])

source_evidence = pathlib.Path(
    "evidence/core-v08-93deiznu"
)

subprocess.run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=source_evidence,
    check=True,
    stdout=subprocess.DEVNULL,
)

previous = json.loads(
    (source_evidence / "report.json").read_text()
)

assert (
    previous["verdict"]
    == "PASS_CORE_V08_CORRECTNESS"
)

def expr(text):
    return parse(
        ast.parse(text, mode="eval")
    )

def tree(value):
    if isinstance(value, list):
        return tuple(tree(x) for x in value)
    return value

def hardware_rank(metrics):
    return (
        metrics["estimated_throughput_cycles"],
        metrics["estimated_uops"],
        metrics["code_bytes"],
    )

def classify(a, b):
    if b < a:
        return "WIN"
    if b > a:
        return "LOSS"
    return "TIE"


def normalize_contract(ir):

    import re

    triple = 'target triple = "x86_64-pc-linux-gnu"'

    headers = [
        line.strip()
        for line in ir.splitlines()
        if line.strip().startswith("target triple")
    ]

    if headers and headers != [triple]:
        raise ValueError("UNSUPPORTED_TARGET_TRIPLE")

    body = re.sub(
        r'(?m)^target triple\\s*=\\s*"[^"\\n]+"[ \\t]*\\n?',
        "",
        ir,
    ).strip()

    old = "define i64 @superopt(i64 %x)"
    new = "define i64 @superopt(i64 noundef %x)"

    if body.count(old) == 1:
        body = body.replace(old,new,1)

    elif body.count(new) != 1:
        raise ValueError("UNSUPPORTED_CONTRACT")

    return triple + "\\n\\n" + body + "\\n"


def check(source, target, name, expected):
    original_dir = root / name

    original_dir.mkdir(
        parents=True,exist_ok=True
    )

    (original_dir/"original-source.ll").write_text(source)
    (original_dir/"original-target.ll").write_text(target)

    result = verify_alive(
        normalize_contract(source),
        normalize_contract(target),
        original_dir,
    )

    result["expected"] = expected
    result["check"] = name

    print(json.dumps(result), flush=True)

    return result

report = {
    "project": "SuperOptCompiler",
    "architecture": "standalone",
    "version": "0.9.4",
    "alive2_revision": os.environ["REVISION"],
    "alive2_llvm_version": os.environ["VERSION"],
    "alive2_binary_sha256": hashlib.sha256(
        pathlib.Path(
            os.environ["ALIVE"]
        ).read_bytes()
    ).hexdigest(),
    "canaries": [],
    "cases": [],
    "corrected_machine_model": {
        "WIN": 0,
        "TIE": 0,
        "LOSS": 0,
    },
    "global_target_110": "NOT_PROVEN",
}

canaries = [
    (
        "positive_identity",
        "x+0", "x", "PASS",
    ),
    (
        "positive_overflow",
        "x*18446744073709551615+x",
        "0", "PASS",
    ),
    (
        "negative_add",
        "x+1", "x", "FAIL",
    ),
    (
        "negative_mask",
        "x&255", "x", "FAIL",
    ),
    (
        "negative_multiplication",
        "x*2", "x*3", "FAIL",
    ),
    (
        "negative_constant",
        "0", "1", "FAIL",
    ),
]

for name, source, target, expected in canaries:

    result = check(
        emit_llvm(expr(source)),
        emit_llvm(expr(target)),
        name,
        expected,
    )

    report["canaries"].append(result)

canaries_ok = all(
    x["verdict"] == x["expected"]
    for x in report["canaries"]
)

if canaries_ok:

    for index, item in enumerate(previous["cases"]):

        source = emit_llvm(
            expr(item["expression"])
        )

        target = (
            source_evidence
            / f"case-{index:02d}"
            / "candidate.ll"
        ).read_text()

        # Use the actual preserved candidate IR.
        expected_ir = emit_llvm(
            tree(item["candidate"])
        )

        body = "\n".join(
            line for line in target.splitlines()
            if not line.startswith("target triple")
        ).strip()

        if normalize_contract(body) != normalize_contract(expected_ir):
            raise RuntimeError(
                "CANDIDATE_EVIDENCE_MISMATCH"
            )

        forward = check(
            source,
            target,
            f"case-{index:02d}/forward",
            "PASS",
        )

        reverse = check(
            target,
            source,
            f"case-{index:02d}/reverse",
            "PASS",
        )

        a = hardware_rank(
            item["baseline_machine"]
        )

        b = hardware_rank(
            item["selected_machine"]
        )

        comparison = classify(a,b)

        report[
            "corrected_machine_model"
        ][comparison] += 1

        report["cases"].append({
            "expression": item["expression"],
            "forward": forward,
            "reverse": reverse,
            "machine_comparison": comparison,
        })

results = [
    result
    for case in report["cases"]
    for result in (
        case["forward"], case["reverse"]
    )
]

report["translation_checks"] = len(results)

report["translation_pass"] = sum(
    x["verdict"] == "PASS"
    for x in results
)

report["translation_fail"] = sum(
    x["verdict"] == "FAIL"
    for x in results
)

report["translation_abstain"] = sum(
    x["verdict"] == "ABSTAIN"
    for x in results
)

if not canaries_ok:
    verdict = "FAIL_ALIVE2_CANARY_GATE"

elif report["translation_fail"]:
    verdict = "FAIL_TRANSLATION_VALIDATION"

elif (
    len(results) != 20
    or report["translation_abstain"]
):
    verdict = "ABSTAIN_TRANSLATION_VALIDATION"

else:
    verdict = "PASS_CORE_V094_ALIVE2"

report["verdict"] = verdict

(root / "report.json").write_text(
    json.dumps(report, indent=2)
)

manifest = []

for file in sorted(root.rglob("*")):
    if file.is_file():
        digest = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()

        manifest.append(
            f"{digest}  {file.relative_to(root)}"
        )

(root / "SHA256SUMS").write_text(
    "\n".join(manifest) + "\n"
)

subprocess.run(
    ["sha256sum", "-c", "SHA256SUMS"],
    cwd=root,
    check=True,
    stdout=subprocess.DEVNULL,
)

print("\n=== SUPEROPT V0.9 FINAL ===")
print(json.dumps(report, indent=2))
print("EVIDENCE_HASH_CHECK: PASS")
print("EVIDENCE_DIRECTORY:", root)

raise SystemExit(
    0 if verdict == "PASS_CORE_V094_ALIVE2"
    else 3
)
