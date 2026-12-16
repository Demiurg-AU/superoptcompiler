"""AUD-P3-05..09: the owner acceptance runner survives hangs and crashes, keeps evidence, resumes, always seals."""
import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.portability import owner_native_check as onc  # noqa: E402

PROJECT = {
    "tests/test_a.py": '''
        def test_pass():
            assert True
        def test_fail():
            assert 1 == 2
    ''',
    "tests/test_b.py": '''
        import subprocess, sys, threading, time, os
        def test_hang_with_child():
            print("BEFORE-HANG-OUTPUT", flush=True)
            sys.stderr.write("BEFORE-HANG-ERR\\n")
            p = subprocess.Popen(["sleep", "1000"])
            open(os.environ["CHILD_PID_FILE"], "w").write(str(p.pid))
            lock = threading.Lock(); lock.acquire(); lock.acquire()      # self-deadlock, as in AUD-P3-10
        def test_after_hang():
            assert True
    ''',
    "tests/test_c.py": '''
        import os
        def test_crash():
            os.abort()
        def test_after_crash():
            assert True
    ''',
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    for rel, src in PROJECT.items():
        f = proj / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(src))
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(onc, "TEST_TIMEOUT", 4)
    monkeypatch.setattr(onc, "NO_PROGRESS", 60)
    monkeypatch.setenv("CHILD_PID_FILE", str(tmp_path / "child.pid"))
    return proj, run, tmp_path


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    st = Path(f"/proc/{pid}/stat").read_text().split()[2] if Path(f"/proc/{pid}/stat").exists() else "X"
    return st != "Z"


def test_hang_and_crash_are_attributed_and_the_rest_still_runs(project):
    proj, run, tmp = project
    meta, st = onc.run_pytest(proj, run, "branch", {})
    assert st["tests.test_a::test_pass"] == "PASS" and st["tests.test_a::test_fail"] == "FAIL"
    assert st["tests.test_b::test_hang_with_child"] == "ERROR" and st["tests.test_b::test_after_hang"] == "PASS"
    assert st["tests.test_c::test_crash"] == "ERROR" and st["tests.test_c::test_after_crash"] == "PASS"
    kinds = {i["nodeid"]: i["kind"] for i in meta["incidents"]}
    assert kinds == {"tests/test_b.py::test_hang_with_child": "TEST_TIMEOUT", "tests/test_c.py::test_crash": "TEST_CRASH"}
    assert meta["junit_ok"] and meta["rc"] == 1 and meta["n_tests"] == 6 and meta["segments"] == 3
    assert meta["statuses_from_journal"] == 3              # test_pass, test_fail (seg 0) and test_after_hang (seg 1)


def test_timeout_keeps_stack_output_and_kills_children(project):
    proj, run, tmp = project
    meta, _ = onc.run_pytest(proj, run, "branch", {})
    inc = [i for i in meta["incidents"] if i["kind"] == "TEST_TIMEOUT"][0]
    stack = (run / inc["stack_file"]).read_text()
    assert "test_hang_with_child" in stack and "TIMEOUT after 4 s" in stack
    hang = run / "branch.hangs"
    assert "BEFORE-HANG-OUTPUT" in next(hang.glob("*.stdout.txt")).read_text()
    assert "BEFORE-HANG-ERR" in next(hang.glob("*.stderr.txt")).read_text()
    procs = json.loads(next(hang.glob("*.processes.json")).read_text())
    child = int((tmp / "child.pid").read_text())
    assert any(p["pid"] == child and "sleep" in p["cmdline"] for p in procs)
    assert not _alive(child)                               # the hung test's child was killed
    ev = [json.loads(x) for x in (run / "branch.progress.jsonl").read_text().splitlines()]
    assert {"timeout", "start", "end", "result"} <= {e["event"] for e in ev}


def test_interrupted_run_resumes_from_a_verified_checkpoint_and_refuses_a_tampered_one(project, monkeypatch):
    proj, run, tmp = project
    monkeypatch.setattr(onc, "MAX_SEGMENTS", 1)           # "interrupted" after the first segment
    meta1, _ = onc.run_pytest(proj, run, "branch", {})
    assert meta1["junit_ok"] is False and meta1["junit_error"] == "MAX_SEGMENTS"
    monkeypatch.setattr(onc, "MAX_SEGMENTS", 64)
    meta2, st = onc.run_pytest(proj, run, "branch", {})
    assert meta2["junit_ok"] and meta2["n_tests"] == 6 and meta2["segments"] == 3
    ck = run / "branch.checkpoint.json"
    onc._verified_checkpoint(ck, run)                     # untouched: accepted
    seg = json.loads(ck.read_text())["segments"][-1]
    f = run / seg["junit"]
    saved = f.read_bytes()
    f.write_bytes(saved + b"<!-- x -->")
    with pytest.raises(RuntimeError, match="RESUME_CHECKPOINT_TAMPERED"):
        onc._verified_checkpoint(ck, run)
    f.write_bytes(saved)
    j = run / "branch.progress.jsonl"
    j.write_text(j.read_text().replace('"outcome": "passed"', '"outcome": "failed"', 1))
    with pytest.raises(RuntimeError, match="RESUME_CHECKPOINT_TAMPERED:branch.progress.jsonl"):
        onc._verified_checkpoint(ck, run)


def test_finish_seals_even_when_the_run_aborted_or_the_gate_fails(tmp_path):
    run = tmp_path / "RUN"
    run.mkdir()
    (run / "partial.log").write_text("x")
    rc = onc.finish(run, {"aborted": "KeyboardInterrupt:"}, [])
    rep = json.loads((run / "owner-check.json").read_text())
    assert rc == 1 and rep["verdict"] != "PASS"
    sums = (run / "SHA256SUMS").read_text()
    assert "owner-check.json" in sums and "partial.log" in sums


def test_report_is_announced_only_if_the_final_json_exists_and_parses():
    s = (ROOT / "scripts/portability/owner_native_04r.sh").read_text()
    assert 'json.load(open(sys.argv[1]))' in s and "REPORT_MISSING_OR_INVALID" in s
    body = s[s.index("report() {"):s.index("\n}\n", s.index("report() {"))]
    assert body.index("json.load(open(sys.argv[1]))") < body.index('echo "REPORT=') < body.index("REPORT_MISSING_OR_INVALID")
    assert s.count('echo "REPORT=') == 1                     # announced nowhere else


def test_finish_seals_when_the_gate_itself_raises(tmp_path):
    run = tmp_path / "RUN2"
    run.mkdir()
    rc = onc.finish(run, {"pytest_branch": "garbage", "delta": "garbage"}, ["x"])
    rep = json.loads((run / "owner-check.json").read_text())
    assert rc == 1 and rep["verdict"] == "HOLD" and rep["gate_error"].startswith("AttributeError")
    assert "owner-check.json" in (run / "SHA256SUMS").read_text()
