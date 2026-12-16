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
import time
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


TEST_TIMEOUT = int(os.environ.get("SUPEROPT_TEST_TIMEOUT", "900"))     # AUD-P3-05: per test, not per run
NO_PROGRESS = TEST_TIMEOUT + 180                                      # runner-side: no journal event at all
MAX_SEGMENTS = 64
TIMEOUT_EXIT = 70                                                     # superopt_guard_plugin


def _junit_key(nodeid: str) -> str:
    parts = nodeid.split("::")
    return ".".join([parts[0][:-3].replace("/", ".")] + parts[1:-1]) + "::" + parts[-1]


def _journal(prog: Path) -> list[dict]:
    if not prog.exists():
        return []
    out = []
    for line in prog.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:                  # a torn last line after a hard kill
            out.append({"event": "torn_line"})
    return out


def _active(events: list[dict]) -> str | None:
    open_ = None
    for e in events:
        if e.get("event") == "start":
            open_ = e["nodeid"]
        elif e.get("event") == "end" and e.get("nodeid") == open_:
            open_ = None
    return open_


def _save_checkpoint(ck: Path, state: dict) -> None:
    tmp = ck.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, ck)


def _journal_digest(prog: Path) -> dict:
    data = prog.read_bytes() if prog.exists() else b""
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _verified_checkpoint(ck: Path, run_dir: Path) -> dict:
    """AUD-P3-09: resume only from a checkpoint whose recorded files (segment junit/logs and the journal prefix it
    was taken at) are unchanged."""
    if not ck.exists():
        return {"segments": [], "incidents": []}
    state = json.loads(ck.read_text())
    j = state.get("journal")
    if j is not None:
        prog = run_dir / state["journal_file"]
        data = prog.read_bytes()[: j["bytes"]] if prog.exists() else b""
        if len(data) != j["bytes"] or hashlib.sha256(data).hexdigest() != j["sha256"]:
            raise RuntimeError(f"RESUME_CHECKPOINT_TAMPERED:{state['journal_file']}")
    for seg in state["segments"]:
        for key in ("junit", "stdout", "stderr"):
            f = run_dir / seg[key]
            want = seg.get(key + "_sha256")
            if want is not None and (not f.exists() or sha256(f) != want):
                raise RuntimeError(f"RESUME_CHECKPOINT_TAMPERED:{seg[key]}")
    return state


def _kill_group(pgid: int) -> list[int]:
    import signal
    left = []
    try:
        os.killpg(pgid, 0)
        left = [pgid]
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    return left


def run_pytest(cwd: Path, run_dir: Path, tag: str, msgs: dict | None = None) -> tuple[dict, dict]:
    """AUD-P3-05..09: pytest in SEGMENTS. Each segment journals start/end of every test (fsync); a test over
    TEST_TIMEOUT has its thread stacks + process tree saved and the segment exits (code 70); a crash is attributed to
    the last active test; leftover children are killed with the process group; stdout/stderr go to files as they are
    produced; a verified checkpoint after every segment lets an interrupted run resume. Timeouts and crashes are
    ERROR statuses (never PASS)."""
    prog, ck = run_dir / f"{tag}.progress.jsonl", run_dir / f"{tag}.checkpoint.json"
    done_file, hang = run_dir / f"{tag}.done.txt", run_dir / f"{tag}.hangs"
    cause_log = run_dir / f"{tag}.captured-stderr.jsonl"
    state = _verified_checkpoint(ck, run_dir)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(cwd), str(WITNESS_DIR)]),
               SUPEROPT_CAUSE_LOG=str(cause_log), SUPEROPT_PROGRESS=str(prog), SUPEROPT_TEST_TIMEOUT=str(TEST_TIMEOUT),
               SUPEROPT_HANG_DIR=str(hang), SUPEROPT_DESELECT=str(done_file))
    finished = bool(state["segments"]) and state["segments"][-1].get("finished")
    while not finished and len(state["segments"]) < MAX_SEGMENTS:
        n = len(state["segments"])
        ev = _journal(prog)
        done = {e["nodeid"] for e in ev if e.get("event") == "end"} | {i["nodeid"] for i in state["incidents"]}
        done_file.write_text("\n".join(sorted(done)) + "\n")
        seg = {"index": n, "junit": f"{tag}.seg{n:02d}.junit.xml", "stdout": f"{tag}.seg{n:02d}.stdout.log",
               "stderr": f"{tag}.seg{n:02d}.stderr.log", "deselected_before": len(done)}
        start_events = len(ev)
        with open(run_dir / seg["stdout"], "w") as out, open(run_dir / seg["stderr"], "w") as err:
            p = subprocess.Popen([sys.executable, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider",
                                  "-p", "superopt_cause_plugin", "-p", "superopt_guard_plugin",
                                  f"--junitxml={run_dir / seg['junit']}"], cwd=cwd, env=env, stdout=out, stderr=err,
                                 start_new_session=True)
            last, last_len, rc = time.time(), -1, None
            while rc is None:
                try:
                    rc = p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    size = prog.stat().st_size if prog.exists() else 0
                    if size != last_len:
                        last, last_len = time.time(), size
                    elif time.time() - last > NO_PROGRESS:          # hang outside a test (collection, teardown)
                        _kill_group(p.pid)
                        rc = "NO_PROGRESS"
        seg["rc"] = rc
        seg["leftover_process_group_killed"] = bool(_kill_group(p.pid))
        new = _journal(prog)[start_events:]
        active = _active(_journal(prog))
        tmo = [e for e in new if e.get("event") == "timeout"]
        if rc == TIMEOUT_EXIT and tmo:
            state["incidents"].append({"nodeid": tmo[-1]["nodeid"], "kind": "TEST_TIMEOUT", "segment": n,
                                       "limit_s": tmo[-1].get("limit_s"), "stack_file": f"{tag}.hangs/" + tmo[-1]["stack_file"]})
        elif active is not None:
            state["incidents"].append({"nodeid": active, "kind": "TEST_CRASH" if rc != "NO_PROGRESS" else "NO_PROGRESS",
                                       "segment": n, "rc": rc})
        elif rc not in (0, 1, 5):
            seg["finished"] = True                    # not attributable to a test: the run is invalid (gate sees rc)
            seg["unattributed_failure"] = True
        else:
            seg["finished"] = True
        for key in ("junit", "stdout", "stderr"):
            f = run_dir / seg[key]
            seg[key + "_sha256"] = sha256(f) if f.exists() else None
        state["segments"].append(seg)
        state["journal_file"], state["journal"] = prog.name, _journal_digest(prog)
        _save_checkpoint(ck, state)
        finished = seg.get("finished", False)
    st: dict = {}
    meta: dict = {"segments": len(state["segments"]), "incidents": state["incidents"],
                  "per_test_timeout_s": TEST_TIMEOUT, "checkpoint": ck.name}
    try:
        for seg in state["segments"]:
            j = run_dir / seg["junit"]
            if j.exists():
                part = statuses(j, msgs)
                dup = set(part) & set(st)
                if dup:
                    raise JunitError(f"DUPLICATE_ACROSS_SEGMENTS:{sorted(dup)[0]}")
                st.update(part)
        # a segment that ended by timeout/crash wrote no junit: its finished tests are taken from the journal
        outcome = {}
        for e in _journal(prog):
            if e.get("event") == "result":
                o = e["outcome"]
                outcome[e["nodeid"]] = ("PASS" if o == "passed" else "SKIP" if o == "skipped" else
                                        "FAIL" if e.get("when") == "call" else "ERROR")
        from_journal = 0
        for nid, o in outcome.items():
            k = _junit_key(nid)
            if k not in st:
                st[k] = o
                from_journal += 1
                if msgs is not None and o in ("FAIL", "ERROR"):
                    msgs[k] = "[status from the progress journal; the segment's junit was lost at a timeout/crash]"
        meta["statuses_from_journal"] = from_journal
        for inc in state["incidents"]:
            k = _junit_key(inc["nodeid"])
            st[k] = "ERROR"
            if msgs is not None:
                msgs[k] = f"{inc['kind']}: {json.dumps(inc)}"
        if msgs is not None and cause_log.exists():
            for line in cause_log.read_text().splitlines():
                e = json.loads(line)
                k = nodeid_to_junit(e["nodeid"])
                msgs[k] = (msgs.get(k) or "") + "\n[captured stderr] " + (e.get("stderr") or "") + \
                    "\n[captured stdout] " + (e.get("stdout") or "")
        last = state["segments"][-1] if state["segments"] else {}
        complete = bool(last.get("finished")) and not last.get("unattributed_failure")
        meta.update(junit_ok=complete and bool(st), n_tests=len(st),
                    rc=(1 if any(v in ("FAIL", "ERROR") for v in st.values()) else 0) if complete else last.get("rc"))
        if not complete:
            meta["junit_error"] = "RUN_INCOMPLETE" if len(state["segments"]) < MAX_SEGMENTS else "MAX_SEGMENTS"
    except (OSError, JunitError, Exception) as e:  # noqa: BLE001 - any parse failure invalidates the run
        meta.update(junit_ok=False, junit_error=str(e)[:200], n_tests=0, rc=meta.get("rc", "PARSE_ERROR"))
    meta["tail"] = [f"{len(st)} tests in {len(state['segments'])} segment(s), {len(state['incidents'])} incident(s)"]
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
    ap.add_argument("--resume", default=None,
                    help="AUD-P3-09: continue an interrupted run in this RUN directory from its verified checkpoints")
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
    if a.resume:
        run_dir = Path(a.resume).resolve()
        if (EV / a.out_name).resolve() not in run_dir.parents or not (run_dir / "owner-check.partial.json").is_file():
            ap.error("--resume must name a RUN directory of this --out-name with an owner-check.partial.json")
        if (run_dir / "owner-check.json").exists():
            ap.error("this run is already finished (owner-check.json exists); results are never overwritten")
        rep = json.loads((run_dir / "owner-check.partial.json").read_text())
        if rep.get("head") != sh(["git", "rev-parse", "HEAD"]).stdout.strip():
            ap.error("--resume at a different commit than the interrupted run")
        rep.setdefault("resumed", []).append(dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    else:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = EV / a.out_name / f"RUN-{stamp}-{os.getpid()}"
        run_dir.mkdir(parents=True, exist_ok=False)                   # AUD-002
        rep = {}
    frozen: list = []
    try:
        return _main_phases(a, run_dir, rep)
    except BaseException as e:  # noqa: BLE001 - AUD-P3-06/08: every abort still leaves a report and SHA256SUMS
        rep["aborted"] = f"{type(e).__name__}:{str(e)[:300]}"
        try:
            frozen = json.loads(FROZEN.read_text())["ids"] if FROZEN.exists() else []
        except Exception:  # noqa: BLE001
            frozen = []
        return finish(run_dir, rep, frozen)


def _partial(run_dir: Path, rep: dict) -> None:
    """AUD-P3-06: the report as far as it got, after every phase (atomic)."""
    tmp = run_dir / "owner-check.partial.tmp"
    tmp.write_text(json.dumps(rep, indent=2) + "\n")
    os.replace(tmp, run_dir / "owner-check.partial.json")


def _main_phases(a, run_dir: Path, rep: dict) -> int:
    rep.update({"env_label": a.env_label, "env_detected": environment(),
                 "head": sh(["git", "rev-parse", "HEAD"]).stdout.strip(),
                 "worktree_dirty": bool(sh(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip()),
                 "frozen_new_ids_sha256": sha256(FROZEN) if FROZEN.exists() else None})

    rep["committed_checksums"] = verify_committed()                    # AUD-007: fail fast
    frozen = json.loads(FROZEN.read_text())["ids"] if FROZEN.exists() else []
    if not rep["committed_checksums"] or not all(rep["committed_checksums"].values()) or not frozen:
        rep["aborted"] = "EVIDENCE_INTEGRITY: committed checksums mismatch or frozen id list missing"
        return finish(run_dir, rep, frozen)

    _partial(run_dir, rep)
    if "evidence_run" not in rep:
        try:
            ev = sh([sys.executable, "scripts/portability/port01_evidence.py", "--out", str(run_dir / "port01"),
                     "--env-label", a.env_label], timeout=1800)
            rep["evidence_run"] = {"rc": ev.returncode, "stderr_tail": ev.stderr.strip().splitlines()[-3:]}
        except subprocess.TimeoutExpired as e:          # AUD-P3-07: output kept, cause named
            (run_dir / "port01.timeout.stdout.log").write_text(str(e.stdout or ""))
            (run_dir / "port01.timeout.stderr.log").write_text(str(e.stderr or ""))
            rep["evidence_run"] = {"rc": "TIMEOUT", "limit_s": 1800}
        _partial(run_dir, rep)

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
    if "witness" in rep:
        pass                                            # resumed: done before the interruption
    elif legacy != "PASS":
        rep["witness"] = {"status": "NOT_RUN", "why": f"CPU contract holds on this machine ({legacy}); production kernels cannot run"}
    else:
        sys.path.insert(0, str(WITNESS_DIR))
        import harness  # noqa: PLC0415
        rows = harness.run(ROOT, [junit_to_nodeid(i) for i in wit_ids], ("avx512",), run_dir / "witness",
                           isa_level_instances=1)
        rep["witness"] = {"status": "RUN", "gdb": shutil.which("gdb"),
                          "rows": {nodeid_to_junit(k): v for k, v in rows.items()}}

    _partial(run_dir, rep)
    msgs: dict = {}
    rep["pytest_branch"], after = run_pytest(ROOT, run_dir, "branch", msgs)
    rep["production_kernels"] = production_kernels(after, msgs)
    _partial(run_dir, rep)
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
    try:
        allowed = json.loads((EV / "PORT-02c" / "expected-transitions.json").read_text())[
            "expected_existing_tests"]["fail_to_pass"]
        pre = json.loads(PRE02D.read_text())
        allowed_cc = pre["allowed_in_owner_gate"]["CAUSE_CHANGE"]["ids"]
        cls = json.loads(CLS02D.read_text())["rows"]
        exp = json.loads(FROZEN.read_text()).get("expected") if FROZEN.exists() else None
        ren = json.loads(FROZEN.read_text()).get("renamed") if FROZEN.exists() else None
        rep["gate"] = evaluate(rep, frozen, allowed, allowed_cc, cls, expected_new_status=exp, renamed=ren)
        rep["verdict"] = rep["gate"]["OWNER_ACCEPTANCE"]["status"]
        if rep.get("aborted") and rep["verdict"] == "PASS":
            rep["verdict"] = "HOLD"                     # an aborted run is never a PASS
    except Exception as e:  # noqa: BLE001 - AUD-P3-08: a gate error still leaves a report and SHA256SUMS
        rep["gate_error"] = f"{type(e).__name__}:{str(e)[:300]}"
        rep.setdefault("gate", {})
        rep["verdict"] = "HOLD"
    (run_dir / "owner-check.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    files = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (run_dir / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.relative_to(run_dir)}\n" for p in files))
    print(json.dumps({k: v.get("status", "?") + ("" if v.get("required", True) else " (informational)")
                      for k, v in rep.get("gate", {}).items()}, indent=1))
    try:
        shown = run_dir.relative_to(ROOT)
    except ValueError:
        shown = run_dir
    print(f"\nverdict: {rep['verdict']}\nevidence: {shown}")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
