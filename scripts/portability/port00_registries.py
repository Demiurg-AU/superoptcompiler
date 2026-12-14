"""PORT-00: baseline snapshot, numerical-contract and kernel-requirement registries.

Read-only with respect to the compiler: scans sources, queries tool versions and
converts an existing pytest JUnit XML into a per-test status map. Writes JSON into
evidence/portability/PORT-00/.  Usage:

    python3 scripts/portability/port00_registries.py [--junit PATH] [--lake-log PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evidence" / "portability" / "PORT-00"
SCAN_DIRS = ("frontend", "optimizer", "verifier", "runtime", "backend", "scripts")


def _run(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (out.stdout or out.stderr).strip().splitlines()
    return text[0] if text else ""


def _py_files():
    for d in SCAN_DIRS:
        yield from sorted((ROOT / d).rglob("*.py"))
    yield ROOT / "superopt.py"


def baseline() -> dict:
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                            text=True).stdout.splitlines()
    tools = {
        "python": sys.version.split()[0],
        "gcc": _run(["gcc", "--version"]),
        "clang": _run(["clang", "--version"]),
        "clang-22": _run(["clang-22", "--version"]),
        "mlir-opt-22": _run(["mlir-opt-22", "--version"]),
        "alive-tv": _run(["alive-tv", "--version"]),
        "cargo": _run(["cargo", "--version"]),
        "rustc": _run(["rustc", "--version"]),
        "lean": _run(["lean", "--version"]),
        "lake": _run(["lake", "--version"]),
        "qemu-x86_64": _run(["qemu-x86_64", "--version"]),
        "qemu-aarch64": _run(["qemu-aarch64", "--version"]),
    }
    try:
        import z3  # noqa: PLC0415
        tools["z3"] = z3.get_version_string()
    except ImportError:
        tools["z3"] = None
    cpu = {}
    try:
        block = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        for line in block.splitlines():
            k, _, v = line.partition(":")
            if k.strip() in ("vendor_id", "cpu family", "model", "model name"):
                cpu[k.strip()] = v.strip()
    except OSError:
        pass
    return {
        "task": "PORT-00",
        "head": head,
        "worktree_clean": not status,
        "uncommitted_entries": status,
        "environment": {
            "kind": "NATIVE_SANDBOX",
            "note": "Anthropic cloud sandbox, not the owner's WSL workstation",
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu": cpu,
        },
        "tools": tools,
        "restore": f"git checkout {head}",
    }


NUM_RE = re.compile(r"bit.?exact|bitwise_ieee|BITWISE|0ULP|0_ULP|zero_ulp", re.I)

# Explicit, text-grounded classifications. Everything else stays CONTRACT_UNRESOLVED.
NUM_CLASSIFY = {
    "frontend/gemm_avx512.py": ("BIT_EXACT@backend",
        "docstring binds the claim to 'the exact emitter schedule' (k<=kc); "
        "a different reduction order is outside the claim"),
    "frontend/batch_invariant_reduction.py": ("BIT_EXACT@backend",
        "claim is batch invariance B=1 vs B=N on one reduction schedule"),
    "frontend/bf16_avx512.py": ("BIT_EXACT@cross",
        "bf16->f32 upcast is an exact widening (append 16 zero bits); "
        "holds on any IEEE-754 backend, independent of schedule"),
}


def numerical_contracts() -> dict:
    entries = []
    for path in _py_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("scripts/portability/"):
            continue
        for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not NUM_RE.search(line):
                continue
            if "bitwise" in line.lower() and "ieee" not in line.lower() and "identical" not in line.lower():
                continue  # integer bitwise ops (and/or/xor), not a numerical contract
            scope, why = NUM_CLASSIFY.get(rel, ("CONTRACT_UNRESOLVED",
                "claim text does not state between which backends/schedules it holds"))
            entries.append({"file": rel, "line": no, "text": line.strip()[:160],
                            "scope": scope, "justification": why})
    summary: dict[str, int] = {}
    for e in entries:
        summary[e["scope"]] = summary.get(e["scope"], 0) + 1
    return {"task": "PORT-00", "rule": "unclear scope -> CONTRACT_UNRESOLVED; no automatic "
            "reclassification of @cross to @backend", "summary": summary, "entries": entries}


def _macro_features(compiler: str, march: str) -> list[str] | None:
    exe = shutil.which(compiler)
    if exe is None:
        return None
    base = subprocess.run([exe, "-march=x86-64", "-dM", "-E", "-x", "c", os.devnull],
                          capture_output=True, text=True).stdout
    tgt = subprocess.run([exe, f"-march={march}", "-dM", "-E", "-x", "c", os.devnull],
                         capture_output=True, text=True).stdout
    pick = lambda s: {l.split()[1] for l in s.splitlines()  # noqa: E731
                      if re.fullmatch(r"#define __[A-Z0-9_]+__ 1", l.strip())}
    return sorted(pick(tgt) - pick(base))


def kernel_requirements() -> dict:
    sites = []
    for path in _py_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("scripts/portability/"):
            continue
        for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for m in re.finditer(r"-march=([A-Za-z0-9_-]+)|-mavx512[a-z0-9]*|-mamx[a-z0-9-]*", line):
                sites.append({"file": rel, "line": no, "flag": m.group(0)})
    sys.path.insert(0, str(ROOT))
    from runtime.cpu_contract import CPU_PROFILE, REQUIRED_FLAGS  # noqa: PLC0415
    return {
        "task": "PORT-00",
        "legacy_cpu_contract": {"profile": CPU_PROFILE, "required_linux_flags": sorted(REQUIRED_FLAGS),
                                "model_check": "GenuineIntel family 6 model 141"},
        "compiler_march_tigerlake_features": {
            "gcc": _macro_features("gcc", "tigerlake"),
            "clang": _macro_features("clang", "tigerlake"),
        },
        "arch_flag_sites": sites,
        "arch_flag_counts": {f: sum(1 for s in sites if s["flag"] == f)
                              for f in sorted({s["flag"] for s in sites})},
        "provenance_note": "Artifacts are built at runtime by these call sites; no inventory of the "
                           "instructions actually emitted exists yet (PORT-05). Per PORT-R13 the "
                           "legacy restriction stays in force until that inventory exists.",
    }


def baseline_tests(junit: Path) -> dict:
    tree = ET.parse(junit)
    tests = {}
    for tc in tree.iter("testcase"):
        tid = f"{tc.get('classname')}::{tc.get('name')}"
        status, msg = "PASS", ""
        for tag, st in (("failure", "FAIL"), ("error", "ERROR"), ("skipped", "SKIP")):
            node = tc.find(tag)
            if node is not None:
                status, msg = st, (node.get("message") or "")[:200]
                break
        tests[tid] = {"status": status, "message": msg}
    counts: dict[str, int] = {}
    for t in tests.values():
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    hold = sum(1 for t in tests.values() if "CPU_COMPATIBILITY_HOLD" in t["message"])
    return {"task": "PORT-00", "junit_sha256": hashlib.sha256(junit.read_bytes()).hexdigest(),
            "counts": counts, "cpu_compatibility_hold": hold, "tests": tests}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--junit", type=Path)
    ap.add_argument("--lake-log", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    docs = {"baseline.json": baseline(), "numerical-contracts.json": numerical_contracts(),
            "kernel-requirements.json": kernel_requirements()}
    if a.junit:
        docs["baseline-tests.json"] = baseline_tests(a.junit)
    if a.lake_log:
        text = a.lake_log.read_text(errors="replace")
        docs["baseline.json"]["lake_build"] = {"tail": text.strip().splitlines()[-3:]}
    for name, doc in docs.items():
        (a.out / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: (v.get("summary") or v.get("counts") or v.get("arch_flag_counts") or "ok")
                      for k, v in docs.items()}, indent=1))


if __name__ == "__main__":
    main()
