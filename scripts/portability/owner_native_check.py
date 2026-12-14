"""Owner-side native check of PORT-00/PORT-01 (e.g. on the original Tiger Lake).

Read-only towards committed evidence; installs nothing. Writes only into
evidence/portability/<--out-name>/ (default PORT-01-native-owner).

    python3 scripts/portability/owner_native_check.py --env-label "NATIVE (owner Tiger Lake, WSL2)"

Steps
 1. verify committed SHA256SUMS of PORT-00 and PORT-01
 2. run port01_evidence.py into the new directory (native + whatever QEMU exists)
 3. legacy contract vs new evaluator must agree on this machine
 4. full pytest on this branch AND on the pre-PORT base commit (git worktree) ->
    per-test delta; expected: 0 transitions on existing tests, 22 new tests PASS
 5. list the AVX-512 kernel tests that PASS on both (they execute native code and
    assert results) -> witness of actual execution, not only of eligibility
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "evidence" / "portability"
BASE_COMMIT = "8e463b9"


def sh(cmd, cwd=ROOT, **kw):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, **kw)


def statuses(junit: Path) -> dict[str, str]:
    out = {}
    for tc in ET.parse(junit).iter("testcase"):
        st = "PASS"
        for tag, s in (("failure", "FAIL"), ("error", "ERROR"), ("skipped", "SKIP")):
            if tc.find(tag) is not None:
                st = s
                break
        out[f"{tc.get('classname')}::{tc.get('name')}"] = st
    return out


def pytest(cwd: Path, junit: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=str(cwd))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider",
                        f"--junitxml={junit}"], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=3600)
    return {"rc": p.returncode, "tail": p.stdout.strip().splitlines()[-1:] if p.stdout else []}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-label", required=True)
    ap.add_argument("--out-name", default="PORT-01-native-owner")
    ap.add_argument("--skip-base-run", action="store_true",
                    help="only if the base commit cannot be checked out; the delta is then NOT_TESTED")
    a = ap.parse_args()
    out = EV / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"env_label": a.env_label, "head": sh(["git", "rev-parse", "HEAD"]).stdout.strip()}

    # 1
    rep["committed_checksums"] = {
        st: sh(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=EV / st).returncode == 0
        for st in ("PORT-00", "PORT-01")}

    # 2
    ev = sh([sys.executable, "scripts/portability/port01_evidence.py", "--out", str(out),
             "--env-label", a.env_label], timeout=1800)
    rep["evidence_run"] = {"rc": ev.returncode, "stderr_tail": ev.stderr.strip().splitlines()[-3:]}

    # 3
    sys.path.insert(0, str(ROOT))
    from runtime.cpu_contract import require_cpu  # noqa: PLC0415
    from runtime.hw.discovery import discover  # noqa: PLC0415
    from runtime.hw.dispatch import eligible  # noqa: PLC0415
    from runtime.hw.registry import REGISTRY  # noqa: PLC0415
    try:
        require_cpu()
        legacy = "PASS"
    except RuntimeError as e:
        legacy = str(e)
    h = discover()
    d = eligible(REGISTRY["legacy_tigerlake_native"], h, None)
    rep["legacy_vs_new"] = {"legacy_require_cpu": legacy, "new_evaluator": d.to_json(),
                            "family_model": [h.family, h.model],
                            "agree": (legacy == "PASS") == d.eligible}

    # 4
    with tempfile.TemporaryDirectory(prefix="superopt-base-") as tmp:
        after_x = Path(tmp) / "after.xml"
        rep["pytest_branch"] = pytest(ROOT, after_x)
        after = statuses(after_x)
        if a.skip_base_run:
            rep["delta"] = "NOT_TESTED"
        else:
            wt = Path(tmp) / "base"
            r = sh(["git", "worktree", "add", "--detach", str(wt), BASE_COMMIT])
            if r.returncode != 0:
                rep["delta"] = {"status": "NOT_TESTED", "why": r.stderr.strip()[-300:]}
            else:
                tgt = ROOT / "engine/egraph/target"
                if tgt.exists() and not (wt / "engine/egraph/target").exists():
                    os.symlink(tgt, wt / "engine/egraph/target")
                base_x = Path(tmp) / "base.xml"
                rep["pytest_base"] = pytest(wt, base_x)
                base = statuses(base_x)
                sh(["git", "worktree", "remove", "--force", str(wt)])
                trans = [{"test": t, "from": s, "to": after.get(t, "MISSING")}
                         for t, s in base.items() if after.get(t) != s]
                new = {t: s for t, s in after.items() if t not in base}
                # 5
                native_kernel_tests = sorted(t for t, s in base.items()
                                             if "avx512" in t.lower() and s == "PASS" and after.get(t) == "PASS")
                rep["delta"] = {
                    "base_counts": {s: list(base.values()).count(s) for s in set(base.values())},
                    "branch_counts": {s: list(after.values()).count(s) for s in set(after.values())},
                    "existing_transitions": trans,
                    "new_tests": new,
                    "matches_preregistration": not trans and bool(new)
                                               and all(v == "PASS" for v in new.values()),
                    "avx512_kernel_tests_pass_on_both": native_kernel_tests,
                }

    ok = (all(rep["committed_checksums"].values()) and rep["evidence_run"]["rc"] == 0
          and rep["legacy_vs_new"]["agree"]
          and isinstance(rep.get("delta"), dict) and rep["delta"].get("matches_preregistration", False))
    rep["verdict"] = "PASS" if ok else "CHECK_REQUIRED"
    (out / "owner-check.json").write_text(json.dumps(rep, indent=2) + "\n")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.glob("*.json"))]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    summary = {k: rep[k] for k in ("verdict", "committed_checksums", "legacy_vs_new")}
    if isinstance(rep.get("delta"), dict):
        summary["delta"] = {k: rep["delta"].get(k) for k in ("base_counts", "branch_counts", "matches_preregistration")}
        summary["delta"]["transitions"] = len(rep["delta"].get("existing_transitions", []))
        summary["delta"]["avx512_kernel_tests_pass_on_both"] = len(rep["delta"].get("avx512_kernel_tests_pass_on_both", []))
    print(json.dumps(summary, indent=1))
    print(f"\nevidence: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
