"""Passive pytest plugin (PORT-02d): records stderr/stdout tails of CalledProcessError failures so
failure causes can be coded (runtime.cli exits 3 on ANY exception; pytest's message hides why).
Changes nothing in the tests. Output: $SUPEROPT_CAUSE_LOG (JSON lines)."""
import json
import os
import subprocess


def pytest_runtest_makereport(item, call):
    out = os.environ.get("SUPEROPT_CAUSE_LOG")
    if not out or call.excinfo is None or not isinstance(call.excinfo.value, subprocess.CalledProcessError):
        return
    e = call.excinfo.value

    def tail(x):
        if x is None:
            return None
        return (x.decode(errors="replace") if isinstance(x, bytes) else str(x))[-600:]

    with open(out, "a") as f:
        f.write(json.dumps({"nodeid": item.nodeid, "rc": e.returncode,
                            "stderr": tail(e.stderr), "stdout": tail(e.output)}) + "\n")
