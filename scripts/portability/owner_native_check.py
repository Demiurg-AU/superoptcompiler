"""Owner-side native check of the portability branch (e.g. on the original Tiger Lake).

Read-only towards committed evidence; installs nothing. Every run writes a NEW directory
evidence/portability/<out-name>/RUN-<utc>-<pid>/ and refuses to reuse one (AUD-002).

    python3 scripts/portability/owner_native_check.py --env-label "NATIVE owner Tiger Lake, WSL2"

Steps
 1. verify committed SHA256SUMS of all earlier stages; stop at once on mismatch (AUD-007)
 2. auto-detect the environment (CPU model, hypervisor flag, WSL, kernel, OS); --env-label
    is only a description (AUD-012)
 3. port01_evidence.py into the run directory
 4. legacy require_cpu() vs new evaluator; on the owner machine BOTH must allow (AUD-001)
 5. ISA execution witness: build a test kernel with -march=tigerlake, check zmm in the
    binary, run it, compare with the scalar result, record the binary hash (AUD-004);
    production kernels: the 71 CPU_COMPATIBILITY_HOLD tests of the PORT-00 baseline must run
    and PASS on the owner machine (KERNEL_EXECUTION, NUMERICAL_CORRECTNESS)
 6. full pytest on this branch AND on the pre-PORT base commit; raw junit + logs kept
    (AUD-009); rc/junit completeness checked (AUD-006); worktree removed in finally (AUD-010);
    the base commit gets its own cargo build; toolchain, Cargo.lock, RUSTFLAGS, hashes recorded (AUD-005)
 7. gate: scripts/portability/owner_gate.py against the FROZEN list of new test ids
    evidence/portability/OWNER-CHECK/expected-new-test-ids.json (AUD-003)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "evidence" / "portability"
BASE_COMMIT = "8e463b9"
STAGES = ("PORT-00", "PORT-01", "PORT-02", "PORT-02a", "PORT-02b", "PORT-02c", "PORT-02d", "OWNER-CHECK",
          "INT-port02e/INT-01", "INT-port02e/F13", "INT-port02e/TC-01", "INT-port02e/S07-F03-F04",
          "INT-port02e/CAUSAL-F11-F10-F16", "INT-port02e/REST", "INT-port02e/ACCEPT",
          *(f"CLOUD/C-{i:02d}" for i in range(14)), "CLOUD/ACCEPT")
# OWNER-NATIVE-02 (INT ACCEPT): frozen list with the preregistered status of every new test;
# the PORT-02d/OWNER-CHECK list (131 ids) stays in git unchanged
FROZEN_V2 = EV / "INT-port02e" / "ACCEPT" / "expected-new-test-ids.v2.json"     # OWNER-NATIVE-02 (1823105), unchanged
# OWNER-NATIVE-03 (C-13): the list frozen at the final cloud commit of integration/cloud-completion
FROZEN = EV / "CLOUD" / "ACCEPT" / "expected-new-test-ids.v3.json"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

sys.path.insert(0, str(ROOT))
from scripts.portability.owner_gate import JunitError, cause_code, evaluate, statuses  # noqa: E402

WITNESS_DIR = ROOT / "scripts" / "portability" / "witness"
PRE02D = EV / "PORT-02d" / "expected-transitions.json"
CLS02D = EV / "PORT-02d" / "test-classification.json"


def junit_to_nodeid(t: str) -> str:
    mod, name = t.split("::", 1)
    return mod.replace(".", "/") + ".py::" + name


def nodeid_to_junit(n: str) -> str:
    path, name = n.split("::", 1)
    return path[:-3].replace("/", ".") + "::" + name

HOLD_MARK = "CPU_COMPATIBILITY_HOLD"


def production_kernel_ids() -> list[str]:
    """The production AVX-512 tests frozen by PORT-00 (held by the CPU contract off Tiger Lake)."""
    b = json.loads((EV / "PORT-00" / "baseline-tests.json").read_text())["tests"]
    return sorted(t for t, v in b.items() if HOLD_MARK in v.get("message", ""))


def production_kernels(after: dict, msgs: dict) -> dict:
    ids = production_kernel_ids()
    per = {t: ("HELD" if HOLD_MARK in msgs.get(t, "") else after.get(t, "MISSING")) for t in ids}
    return {"registered": len(ids), "pass": sum(v == "PASS" for v in per.values()),
            "still_held": sum(v == "HELD" for v in per.values()),
            "missing": sum(v == "MISSING" for v in per.values()),
            "other": {t: v for t, v in per.items() if v not in ("PASS", "HELD")},
            "per_test": per}


def cargo_build(engine: Path, target: Path) -> dict:
    """Separate cargo build with its own target dir; records what determines the binary."""
    info = {"rustc": sh(["rustc", "-V"]).stdout.strip() if shutil.which("rustc") else None,
            "cargo_lock_sha256": sha256(engine / "Cargo.lock") if (engine / "Cargo.lock").exists() else None,
            "RUSTFLAGS": os.environ.get("RUSTFLAGS"), "CARGO_BUILD_TARGET": os.environ.get("CARGO_BUILD_TARGET"),
            "target_dir": str(target)}
    if not shutil.which("cargo"):
        return {**info, "rc": None, "error": "cargo not found"}
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    p = subprocess.run(["cargo", "build", "--release", "-q"], cwd=engine, env=env, capture_output=True,
                       text=True, timeout=1800)
    exe = target / "release" / "superopt-egraph"
    return {**info, "rc": p.returncode, "stderr_tail": p.stderr.strip()[-300:],
            "binary_sha256": sha256(exe) if exe.exists() else None}


def sh(cmd, cwd=ROOT, **kw):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, **kw)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def environment() -> dict:
    info: dict = {"machine": platform.machine(), "kernel": platform.release(), "python": platform.python_version()}
    try:
        cpu = Path("/proc/cpuinfo").read_text()
        for key in ("vendor_id", "cpu family", "model", "model name", "microcode"):
            m = re.search(rf"^{key}\s*:\s*(.*)$", cpu, re.M)
            info[key.replace(" ", "_")] = m.group(1).strip() if m else None
        flags = re.search(r"^flags\s*:\s*(.*)$", cpu, re.M)
        info["hypervisor_flag"] = bool(flags and " hypervisor" in f" {flags.group(1)}")
    except OSError:
        info["cpuinfo"] = "unreadable"
    info["wsl"] = "microsoft" in platform.release().lower()
    try:
        osr = Path("/etc/os-release").read_text()
        m = re.search(r'^PRETTY_NAME="?(.*?)"?$', osr, re.M)
        info["os"] = m.group(1) if m else None
    except OSError:
        info["os"] = None
    return info


KERNEL_C = r"""
#include <stdio.h>
#include <immintrin.h>
int main(void){
  int a[64], b[64], c[64]; long s = 0, ref = 0;
  for (int i = 0; i < 64; i++){ a[i] = i * 7 - 100; b[i] = 3 * i + 1; }
  for (int i = 0; i < 64; i += 16){
    __m512i x = _mm512_loadu_si512(a + i), y = _mm512_loadu_si512(b + i);
    _mm512_storeu_si512(c + i, _mm512_add_epi32(x, y));
  }
  for (int i = 0; i < 64; i++){ s += c[i]; ref += (long)a[i] + b[i]; }
  printf("%ld %ld\n", s, ref);
  return s == ref ? 0 : 3;
}
"""


def execution_witness(work: Path) -> dict:
    """Witness that the CPU really executed AVX-512: zmm in the binary + correct result."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc or platform.machine() not in ("x86_64", "AMD64"):
        return {}
    src, exe = work / "zmm_kernel.c", work / "zmm_kernel"
    src.write_text(KERNEL_C)
    b = sh([cc, "-O2", "-march=tigerlake", str(src), "-o", str(exe)])
    if b.returncode != 0:
        return {"build_rc": b.returncode, "error": b.stderr[-300:], "zmm_refs": 0, "rc": None, "result_ok": False}
    od = sh(["objdump", "-d", str(exe)]).stdout if shutil.which("objdump") else ""
    r = sh([str(exe)], timeout=30)
    parts = r.stdout.split()
    return {"compiler": cc, "flags": "-O2 -march=tigerlake", "binary_sha256": sha256(exe),
            "zmm_refs": od.count("%zmm"), "rc": r.returncode, "stdout": r.stdout.strip(),
            "result_ok": len(parts) == 2 and parts[0] == parts[1] and r.returncode == 0,
            "note": "rc -4 / SIGILL means the CPU or OS cannot execute AVX-512"}


def run_pytest(cwd: Path, run_dir: Path, tag: str, msgs: dict | None = None) -> tuple[dict, dict]:
    junit = run_dir / f"{tag}.junit.xml"
    cause_log = run_dir / f"{tag}.captured-stderr.jsonl"
    # passive plugin: records stderr of CalledProcessError failures for cause codes (PORT-02d)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(cwd), str(WITNESS_DIR)]),
               SUPEROPT_CAUSE_LOG=str(cause_log))
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider",
                            "-p", "superopt_cause_plugin", f"--junitxml={junit}"], cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=3600)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = "TIMEOUT", str(e.stdout or ""), str(e.stderr or "")
    (run_dir / f"{tag}.stdout.log").write_text(out)
    (run_dir / f"{tag}.stderr.log").write_text(err)
    meta: dict = {"rc": rc, "tail": out.strip().splitlines()[-1:] if out else []}
    st: dict = {}
    try:
        st = statuses(junit, msgs)
        meta.update(junit_ok=True, n_tests=len(st))
        if msgs is not None and cause_log.exists():
            for line in cause_log.read_text().splitlines():
                e = json.loads(line)
                k = nodeid_to_junit(e["nodeid"])
                msgs[k] = (msgs.get(k) or "") + "\n[captured stderr] " + (e.get("stderr") or "") + \
                    "\n[captured stdout] " + (e.get("stdout") or "")
    except (OSError, JunitError, Exception) as e:  # noqa: BLE001 - any parse failure invalidates the run
        meta.update(junit_ok=False, junit_error=str(e)[:200], n_tests=0)
    return meta, st


def verify_committed() -> dict:
    res = {}
    for stage in STAGES:
        d = EV / stage
        if (d / "SHA256SUMS").exists():
            res[stage] = sh(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=d).returncode == 0
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-label", required=True, help="free-text description; not evidence by itself")
    ap.add_argument("--out-name", default="PORT-01-native-owner")
    ap.add_argument("--skip-base-run", action="store_true",
                    help="only if the base commit cannot be checked out; REGRESSION is then NOT_TESTED")
    ap.add_argument("--frozen", default=None,
                    help="OWNER-NATIVE-04+: frozen list of this run (default: the v3 list of OWNER-NATIVE-03, unchanged)")
    a = ap.parse_args()
    global FROZEN, STAGES
    if a.frozen:
        fz = (ROOT / a.frozen).resolve()
        if EV.resolve() not in fz.parents or not fz.is_file():
            ap.error("--frozen must name a committed list under evidence/portability")
        FROZEN = fz
        # the later stages' evidence is integrity-checked too (OWNER-NATIVE-04: CLOUD2, CLOUD3)
        STAGES = STAGES + tuple(sorted(str(d.parent.relative_to(EV)) for d in EV.glob("CLOUD[23]/*/SHA256SUMS")))
    if not _NAME.match(a.out_name):                                    # AUD-011
        ap.error("--out-name must be a plain directory name ([A-Za-z0-9._-], no '/', no '..')")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EV / a.out_name / f"RUN-{stamp}-{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=False)                       # AUD-002

    rep: dict = {"env_label": a.env_label, "env_detected": environment(),
                 "head": sh(["git", "rev-parse", "HEAD"]).stdout.strip(),
                 "worktree_dirty": bool(sh(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip()),
                 "frozen_new_ids_sha256": sha256(FROZEN) if FROZEN.exists() else None}

    rep["committed_checksums"] = verify_committed()                    # AUD-007: fail fast
    frozen = json.loads(FROZEN.read_text())["ids"] if FROZEN.exists() else []
    if not rep["committed_checksums"] or not all(rep["committed_checksums"].values()) or not frozen:
        rep["aborted"] = "EVIDENCE_INTEGRITY: committed checksums mismatch or frozen id list missing"
        return finish(run_dir, rep, frozen)

    ev = sh([sys.executable, "scripts/portability/port01_evidence.py", "--out", str(run_dir / "port01"),
             "--env-label", a.env_label], timeout=1800)
    rep["evidence_run"] = {"rc": ev.returncode, "stderr_tail": ev.stderr.strip().splitlines()[-3:]}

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
                            "family_model": [h.family, h.model]}

    with tempfile.TemporaryDirectory(prefix="superopt-exec-") as tmp:
        rep["execution_witness"] = execution_witness(Path(tmp))

    # PORT-02d witness chain on the preregistered T5/T6 tests; only meaningful where the CPU
    # contract lets the production kernels run (otherwise every test is held -> NOT_RUN, HOLD).
    cls_rows = json.loads(CLS02D.read_text())["rows"]
    wit_ids = [r["id"] for r in cls_rows if {"T5", "T6"} & set(r["categories"])]
    if legacy != "PASS":
        rep["witness"] = {"status": "NOT_RUN", "why": f"CPU contract holds on this machine ({legacy}); production kernels cannot run"}
    else:
        sys.path.insert(0, str(WITNESS_DIR))
        import harness  # noqa: PLC0415
        rows = harness.run(ROOT, [junit_to_nodeid(i) for i in wit_ids], ("avx512",), run_dir / "witness",
                           isa_level_instances=1)
        rep["witness"] = {"status": "RUN", "gdb": shutil.which("gdb"),
                          "rows": {nodeid_to_junit(k): v for k, v in rows.items()}}

    msgs: dict = {}
    rep["pytest_branch"], after = run_pytest(ROOT, run_dir, "branch", msgs)
    rep["production_kernels"] = production_kernels(after, msgs)
    if a.skip_base_run:
        rep["delta"] = "NOT_TESTED"
    else:
        tmp = Path(tempfile.mkdtemp(prefix="superopt-base-"))
        wt = tmp / "base"
        try:
            r = sh(["git", "worktree", "add", "--detach", str(wt), BASE_COMMIT])
            if r.returncode != 0:
                rep["delta"] = {"status": "NOT_TESTED", "why": r.stderr.strip()[-300:]}
            else:
                # AUD-005: never share the branch's build; the base gets its own target dir
                head_bin = ROOT / "engine/egraph/target/release/superopt-egraph"
                b = cargo_build(wt / "engine/egraph", wt / "engine/egraph/target")
                rep["engine_build"] = {"shared_target": False, "base_rc": b.get("rc"),
                                       "base_binary_sha256": b.get("binary_sha256"),
                                       "branch_binary_sha256": sha256(head_bin) if head_bin.exists() else None,
                                       "base": b}
                base_msgs: dict = {}
                rep["pytest_base"], base = run_pytest(wt, run_dir, "baseline", base_msgs)
                rules = json.loads(PRE02D.read_text())["cause_rules"]["rules"]

                def cz(st, m, t):
                    return cause_code(m.get(t, ""), rules) if st.get(t) in ("FAIL", "ERROR") else None
                trans = []
                for t, s0 in base.items():
                    s1 = after.get(t, "MISSING")
                    c0, c1 = cz(base, base_msgs, t), cz(after, msgs, t)
                    if s1 != s0 or (s0 in ("FAIL", "ERROR") and c0 != c1):
                        trans.append({"test": t, "from": s0, "to": s1, "from_cause": c0, "to_cause": c1})
                rep["failure_causes"] = {"base": {t: cz(base, base_msgs, t) for t in base if base[t] in ("FAIL", "ERROR")},
                                         "branch": {t: cz(after, msgs, t) for t in after if after[t] in ("FAIL", "ERROR")}}
                rep["delta"] = {
                    "base_counts": {s: list(base.values()).count(s) for s in sorted(set(base.values()))},
                    "branch_counts": {s: list(after.values()).count(s) for s in sorted(set(after.values()))},
                    "existing_transitions": trans,
                    "new_tests": {t: s for t, s in after.items() if t not in base},
                }
        finally:                                                       # AUD-010
            rm = sh(["git", "worktree", "remove", "--force", str(wt)]) if wt.exists() else None
            sh(["git", "worktree", "prune"])
            rep["worktree_cleanup"] = "ok" if rm is None or rm.returncode == 0 else rm.stderr.strip()[-200:]
            shutil.rmtree(tmp, ignore_errors=True)
    return finish(run_dir, rep, frozen)


def finish(run_dir: Path, rep: dict, frozen: list[str]) -> int:
    allowed = json.loads((EV / "PORT-02c" / "expected-transitions.json").read_text())[
        "expected_existing_tests"]["fail_to_pass"]
    pre = json.loads(PRE02D.read_text())
    allowed_cc = pre["allowed_in_owner_gate"]["CAUSE_CHANGE"]["ids"]
    cls = json.loads(CLS02D.read_text())["rows"]
    exp = json.loads(FROZEN.read_text()).get("expected") if FROZEN.exists() else None
    ren = json.loads(FROZEN.read_text()).get("renamed") if FROZEN.exists() else None
    rep["gate"] = evaluate(rep, frozen, allowed, allowed_cc, cls, expected_new_status=exp, renamed=ren)
    rep["verdict"] = rep["gate"]["OWNER_ACCEPTANCE"]["status"]
    (run_dir / "owner-check.json").write_text(json.dumps(rep, indent=2) + "\n")
    files = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (run_dir / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.relative_to(run_dir)}\n" for p in files))
    print(json.dumps({k: v["status"] + ("" if v.get("required", True) else " (informational)")
                      for k, v in rep["gate"].items()}, indent=1))
    print(f"\nevidence: {run_dir.relative_to(ROOT)}")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
