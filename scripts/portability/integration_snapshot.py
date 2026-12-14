"""Integration snapshot tool (INT-01, integration/port02e).

snapshot: run the full pytest suite once, write the raw junit, the raw cause log and a per-test
          {status, cause} table (cause codes from the PORT-02d preregistered rules, first match wins).
diff:     compare two snapshots; every transition is classified with owner_gate.classify_transition and
          checked against a preregistered allow-list. Unregistered transitions are reported, never hidden.

Usage:
  python3 scripts/portability/integration_snapshot.py snapshot OUT_DIR [pytest args...]
  python3 scripts/portability/integration_snapshot.py diff BEFORE.json AFTER.json [ALLOWED.json] > report.json
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.portability.owner_gate import cause_code, classify_transition, statuses  # noqa: E402

RULES = json.loads((ROOT / "evidence/portability/PORT-02d/expected-transitions.json").read_text())["cause_rules"]["rules"]


def _env() -> dict:
    tools = {}
    for t in ("clang", "clang-18", "gcc", "gdb", "z3", "mlir-opt", "llc-22", "qemu-aarch64"):
        p = shutil.which(t)
        tools[t] = p
    import numpy
    import pytest
    return {"python": platform.python_version(), "pytest": pytest.__version__, "numpy": numpy.__version__,
            "machine": platform.machine(), "PATH": os.environ.get("PATH", ""), "tools": tools,
            "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            "dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                         capture_output=True, text=True).stdout.strip())}


def snapshot(out: Path, extra: list[str]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    junit, causes = out / "junit.xml", out / "causes.jsonl"
    causes.write_text("")
    env = dict(os.environ, PYTHONPATH=str(ROOT), SUPEROPT_CAUSE_LOG=str(causes))
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "scripts.portability.witness.superopt_cause_plugin",
                         f"--junitxml={junit}", "-o", "junit_family=xunit1", *extra], cwd=ROOT, env=env).returncode
    msgs: dict = {}
    st = statuses(junit, msgs)
    extra_txt: dict = {}
    for line in causes.read_text().splitlines():
        r = json.loads(line)
        extra_txt[r["nodeid"].replace("/", ".").replace(".py::", "::")] = f"{r.get('stderr') or ''} {r.get('stdout') or ''}"
    table = {}
    for k, s in sorted(st.items()):
        c = None if s in ("PASS", "SKIP") else cause_code(msgs.get(k, "") + " " + extra_txt.get(k, ""), RULES)
        table[k] = {"status": s, "cause": c}
        if c is not None:                                   # INT F15/F17: domain beside the stable cause
            from runtime.failure_domains import domain_of
            table[k]["domain"] = domain_of(c)[0]
    counts = {s: sum(1 for v in table.values() if v["status"] == s) for s in ("PASS", "FAIL", "ERROR", "SKIP")}
    snap = {"rc": rc, "seconds": round(time.time() - t0, 1), "env": _env(), "counts": counts, "tests": table}
    (out / "snapshot.json").write_text(json.dumps(snap, indent=1, sort_keys=True))
    return snap


def diff(before: dict, after: dict, allowed: dict | None = None) -> dict:
    allowed = allowed or {}
    allow = {(a["id"], a["class"]) for a in allowed.get("transitions", [])}
    allow_new = set(allowed.get("new_tests", []))
    b, a = before["tests"], after["tests"]
    rows, unregistered = [], []
    for k in sorted(set(b) | set(a)):
        if k not in a:
            cls, f, t = "LOST", b[k]["status"], "MISSING"
        elif k not in b:
            rows.append({"id": k, "class": "NEW", "to": a[k]["status"], "to_cause": a[k]["cause"]})
            if k not in allow_new and not any(k.startswith(p) for p in allow_new if p.endswith("::")):
                unregistered.append(k)
            continue
        else:
            f, t = b[k]["status"], a[k]["status"]
            cls = classify_transition(f, t, b[k]["cause"], a[k]["cause"])
        if cls in ("UNCHANGED", "PERSISTENT"):
            continue
        row = {"id": k, "class": cls, "from": f, "to": t,
               "from_cause": b.get(k, {}).get("cause"), "to_cause": a.get(k, {}).get("cause")}
        row["registered"] = (k, cls) in allow
        rows.append(row)
        if not row["registered"]:
            unregistered.append(k)
    return {"before_counts": before["counts"], "after_counts": after["counts"], "transitions": rows,
            "unregistered": unregistered, "verdict": "PASS" if not unregistered else "FAIL"}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "snapshot":
        s = snapshot(Path(sys.argv[2]), sys.argv[3:])
        print(json.dumps({"rc": s["rc"], "counts": s["counts"], "seconds": s["seconds"]}))
    elif cmd == "diff":
        al = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else None
        r = diff(json.loads(Path(sys.argv[2]).read_text()), json.loads(Path(sys.argv[3]).read_text()), al)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["verdict"] == "PASS" else 1)
    else:
        sys.exit(f"unknown command {cmd}")
