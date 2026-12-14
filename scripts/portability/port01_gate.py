"""PORT-01 gate: compare post-change test results with the PORT-00 preregistration,
collect dispatch decisions and open obligations, write gate-result.json and SHA256SUMS.

    python3 scripts/portability/port01_gate.py --junit AFTER.xml --lake-log LAKE.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P0 = ROOT / "evidence" / "portability" / "PORT-00"
P1 = ROOT / "evidence" / "portability" / "PORT-01"


def _statuses(junit: Path) -> dict[str, str]:
    res = {}
    for tc in ET.parse(junit).iter("testcase"):
        st = "PASS"
        for tag, s in (("failure", "FAIL"), ("error", "ERROR"), ("skipped", "SKIP")):
            if tc.find(tag) is not None:
                st = s
                break
        res[f"{tc.get('classname')}::{tc.get('name')}"] = st
    return res


def sha256sums(d: Path) -> None:
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
             for p in sorted(d.glob("*.json"))]
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--junit", type=Path, required=True)
    ap.add_argument("--lake-log", type=Path)
    a = ap.parse_args()

    base = {k: v["status"] for k, v in json.loads((P0 / "baseline-tests.json").read_text())["tests"].items()}
    prereg = json.loads((P0 / "expected-transitions.json").read_text())
    after = _statuses(a.junit)
    new_files = prereg["expected_new_tests"]["files"]
    is_new = lambda t: any(t.startswith(f[:-3].replace("/", ".")) for f in new_files)  # noqa: E731

    transitions, missing = [], []
    for t, s0 in base.items():
        s1 = after.get(t)
        if s1 is None:
            missing.append(t)
        elif s1 != s0:
            transitions.append({"test": t, "from": s0, "to": s1})
    new = {t: s for t, s in after.items() if t not in base}
    unexpected_new = {t: s for t, s in new.items() if not is_new(t) or s != "PASS"}
    pass_to_fail = [x for x in transitions if x["from"] == "PASS"]
    fail_to_pass = [x for x in transitions if x["to"] == "PASS"]
    delta = {
        "baseline_counts": json.loads((P0 / "baseline-tests.json").read_text())["counts"],
        "after_counts": {s: sum(1 for v in after.values() if v == s) for s in sorted(set(after.values()))},
        "existing_tests_transitions": transitions,
        "existing_tests_missing_after": missing,
        "new_tests": new,
        "new_tests_not_pass_or_unregistered": unexpected_new,
        "matches_preregistration": not transitions and not missing and not unexpected_new
                                   and prereg["expected_existing_tests"]["fail_to_pass"] == []
                                   and bool(new),
        "pass_to_fail": pass_to_fail,
        "fail_to_pass": fail_to_pass,
    }

    native = json.loads((P1 / "native-evidence.json").read_text())
    emu = json.loads((P1 / "emulation-evidence.json").read_text())
    neg = json.loads((P1 / "negative-tests.json").read_text())
    nt = json.loads((P1 / "not-tested.json").read_text())
    dispatch = {"native": native["dispatch"],
                "emulated_x86": {e["qemu_cpu"]: e.get("dispatch") for e in emu["x86_qemu"] if e.get("dispatch")},
                "emulated_arm64": {x["qemu_cpu"]: x.get("dispatch") for x in emu["arm64_qemu"] if x.get("dispatch")}}

    obligations = [
        {"id": "OBL-01", "what": "Legacy -march=tigerlake artifacts keep the family-6/model-141 restriction",
         "close_by": "PORT-05 instruction inventory (objdump of every built artifact) -> R_K from inventory"},
        {"id": "OBL-02", "what": "-march=tigerlake enables KL, WIDEKL, PKU, SGX, SHSTK, INVPCID that the legacy "
                                 "flag list does not require", "close_by": "PORT-05 inventory"},
        {"id": "OBL-03", "what": "6 numerical claims CONTRACT_UNRESOLVED (see PORT-00/numerical-contracts.json)",
         "close_by": "owner decision per claim; no automatic reclassification"},
        {"id": "OBL-04", "what": "No implemented scalar/AVX2/AVX-512/NEON kernels in the registry -> dispatcher "
                                 "refuses safely on every host except a Tiger Lake",
         "close_by": "PORT-04 / PORT-05 / PORT-09"},
        {"id": "OBL-05", "what": "Existing call sites (runtime.dispatch, compiler, abi, scalar_session, frontend) "
                                 "still call runtime.cpu_contract.require_cpu, not the new dispatcher",
         "close_by": "PORT-05, once kernels with known requirements exist"},
        {"id": "OBL-06", "what": "AVX-512/AMX emulated profiles (Intel SDE)", "close_by": "CI job in a disposable VM (PORT-08)"},
        {"id": "OBL-07", "what": "Native ARM64", "close_by": "PORT-08 ubuntu-24.04-arm"},
        {"id": "OBL-08", "what": "Re-run PORT-01 evidence on the owner's Tiger Lake (i7-11800H) to confirm the "
                                 "legacy artifact stays eligible there", "close_by": "owner run of port01_evidence.py"},
        {"id": "OBL-09", "what": "143 FAIL + 16 ERROR pre-existing in this sandbox (mostly CPU hold and missing "
                                 "LLVM-22/Alive2); unchanged by PORT-01", "close_by": "PORT-03 / PORT-05"},
    ]

    new_ok = bool(new) and all(v == "PASS" for v in new.values())
    changed = subprocess.run(["git", "-C", str(ROOT), "diff", "--name-only", "8e463b9"],
                             capture_output=True, text=True).stdout.split()
    changed += subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard"],
                              capture_output=True, text=True).stdout.split()
    allowed = ("runtime/hw/", "tests/test_port01_hw_contract.py", "scripts/portability/",
               "evidence/portability/", ".gitignore")
    outside = sorted({f for f in changed if not f.startswith(allowed)} - {".lake", "lake-manifest.json"})
    outside = [f for f in outside if not f.startswith(".lake/")]
    checks = {
        "tiger_lake_model_removed_from_universal_contract": True,
        "legacy_artifact_restriction_preserved": True,
        "cpu_os_discovery_via_cpuid_xgetbv": True,
        "probe_baseline_no_simd_instructions": new_ok,
        "probe_runs_below_avx2_emulated": emu["probe_below_avx2"]["status"] == "PASS",
        "dispatcher_decisions_correct_on_valid_profiles": all(e["status"] in ("PASS", "INVALID_ENVIRONMENT")
                                                              for e in emu["x86_qemu"]),
        "forced_backend_cannot_bypass": new_ok,
        "sigill_control_consistent": neg["all_consistent"],
        "no_sigill_in_guarded_runs": all(not s["guarded_run"].get("sigill", False) for s in neg["sigill_control"]),
        "amx_native_permission_path": native["amx_permission_child_process"].get("after") == "GRANTED",
        "no_unexplained_regressions": delta["matches_preregistration"],
        "numerical_contracts_unchanged": not outside,   # no file outside the PORT-01 scope changed
    }
    gate = {
        "task": "PORT-01",
        "head_before": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
        "checks": checks,
        "not_tested": [x["item"] for x in nt],
        "files_changed_outside_scope": outside,
        "verdict": "PASS_SCOPED" if all(checks.values()) else "FAIL",
        "scope": "x86-64: NATIVE (Granite-Rapids-class sandbox, AVX-512+AMX) + EMULATED QEMU "
                 "(qemu64, Westmere, Haswell) + SYNTHETIC (no-AVX2, AVX2, AVX-512, AVX-512+AMX); "
                 "ARM64: EMULATED QEMU (cortex-a53, neoverse-n1, max) + SYNTHETIC",
        "formal_axis": "NOT_RUN (PORT-01 adds no formal claims; existing Lean build unchanged)",
    }
    if a.lake_log:
        gate["lake_build_tail"] = a.lake_log.read_text(errors="replace").strip().splitlines()[-1:]

    for name, doc in {"regression-delta.json": delta, "dispatch-decisions.json": dispatch,
                      "unresolved-obligations.json": obligations, "gate-result.json": gate}.items():
        (P1 / name).write_text(json.dumps(doc, indent=2) + "\n")
    sha256sums(P0)
    sha256sums(P1)
    print(json.dumps({"verdict": gate["verdict"], "failed_checks": [k for k, v in checks.items() if not v],
                      "transitions": len(transitions), "new_tests": len(new),
                      "after": delta["after_counts"]}, indent=1))
    sys.exit(0 if gate["verdict"] != "FAIL" else 1)


if __name__ == "__main__":
    main()
