import json, subprocess, os
OUT = os.environ.get("CPE_OUT", "/tmp/port/cpe.jsonl")
def pytest_runtest_makereport(item, call):
    if call.excinfo is not None and isinstance(call.excinfo.value, subprocess.CalledProcessError):
        e = call.excinfo.value
        with open(OUT, "a") as f:
            f.write(json.dumps({"id": item.nodeid, "rc": e.returncode,
                                "stderr": (e.stderr or "")[-400:] if isinstance(e.stderr, str) else repr(e.stderr)[-400:],
                                "stdout": (e.output or "")[-200:] if isinstance(e.output, str) else ""}) + "\n")
