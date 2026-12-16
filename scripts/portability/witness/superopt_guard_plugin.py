"""AUD-P3-05..09: per-test watchdog and progress journal for the owner acceptance run (pytest plugin).

    SUPEROPT_PROGRESS=<file.jsonl>  (required)   start/end/timeout events, flushed + fsync'ed per event
    SUPEROPT_TEST_TIMEOUT=<seconds> (default 900) per-test limit; the global run has no larger timeout to hide behind
    SUPEROPT_HANG_DIR=<dir>         where a hung test's thread stacks and process tree are written
    SUPEROPT_DESELECT=<file>        node ids (one per line) already done in earlier segments (resume)

On a timeout the plugin writes every thread's stack (faulthandler) and the process tree under this pytest, records
{"event": "timeout", "nodeid": ...}, kills the descendant processes and exits the interpreter with code 70: a
deadlocked test cannot be unwound in-process. The runner then resumes the remaining tests in a new segment."""
from __future__ import annotations

import faulthandler
import json
import os
import signal
import threading
import time
from pathlib import Path

TIMEOUT_EXIT = 70
_PROG = os.environ.get("SUPEROPT_PROGRESS")
_LIMIT = float(os.environ.get("SUPEROPT_TEST_TIMEOUT", "900"))
_HANG = Path(os.environ.get("SUPEROPT_HANG_DIR", "."))
_timer: dict = {"t": None}
_cfg: dict = {"config": None}


def pytest_configure(config):
    _cfg["config"] = config


def _event(ev: dict) -> None:
    if not _PROG:
        return
    ev["t"] = round(time.time(), 3)
    with open(_PROG, "a") as f:
        f.write(json.dumps(ev) + "\n")
        f.flush()
        os.fsync(f.fileno())


def descendants(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            for task in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{task}/children") as f:
                    kids = [int(x) for x in f.read().split()]
                out += kids
                todo += kids
        except OSError:
            continue
    return out


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:300]
    except OSError:
        return "?"


def _on_timeout(nodeid: str) -> None:
    _HANG.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in nodeid)[:150]
    stack = _HANG / f"hang-{safe}.stack.txt"
    with open(stack, "w") as f:
        f.write(f"TIMEOUT after {_LIMIT:g} s: {nodeid}\n")
        faulthandler.dump_traceback(file=f, all_threads=True)
    out_err = ("", "")
    try:                                         # AUD-P3-07: the hung test's captured output is kept too
        capman = _cfg["config"].pluginmanager.getplugin("capturemanager")
        out_err = capman.read_global_capture()
    except Exception as e:  # noqa: BLE001
        out_err = ("", f"[capture not readable: {e}]")
    (_HANG / f"hang-{safe}.stdout.txt").write_text(str(out_err[0]))
    (_HANG / f"hang-{safe}.stderr.txt").write_text(str(out_err[1]))
    kids = descendants(os.getpid())
    tree = [{"pid": k, "cmdline": _cmdline(k)} for k in kids]
    (_HANG / f"hang-{safe}.processes.json").write_text(json.dumps(tree, indent=1))
    _event({"event": "timeout", "nodeid": nodeid, "limit_s": _LIMIT, "stack_file": stack.name,
            "children": len(kids)})
    for k in reversed(kids):                     # children first are listed last: kill leaves before parents
        try:
            os.kill(k, signal.SIGKILL)
        except OSError:
            pass
    os._exit(TIMEOUT_EXIT)


def pytest_collection_modifyitems(config, items):
    f = os.environ.get("SUPEROPT_DESELECT")
    if not f or not Path(f).exists():
        return
    done = set(Path(f).read_text().split("\n"))
    keep = [i for i in items if i.nodeid not in done]
    gone = [i for i in items if i.nodeid in done]
    if gone:
        config.hook.pytest_deselected(items=gone)
        items[:] = keep


def pytest_runtest_logstart(nodeid, location):
    _event({"event": "start", "nodeid": nodeid})
    t = threading.Timer(_LIMIT, _on_timeout, args=(nodeid,))
    t.daemon = True
    t.start()
    _timer["t"] = t


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _event({"event": "result", "nodeid": report.nodeid, "when": report.when, "outcome": report.outcome})


def pytest_runtest_logfinish(nodeid, location):
    t = _timer.pop("t", None)
    if t is not None:
        t.cancel()
    _event({"event": "end", "nodeid": nodeid})
