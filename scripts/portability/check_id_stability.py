"""C-01 F14-b: collect test ids with two Python interpreters (two pytest versions) and require identical sets.
Usage: python3 scripts/portability/check_id_stability.py PYTHON_A PYTHON_B [OUT.json]"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def collect(py):
    v = subprocess.run([py, "-c", "import pytest;print(pytest.__version__)"], capture_output=True, text=True).stdout.strip()
    out = subprocess.run([py, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True).stdout
    return v, {l.strip() for l in out.splitlines() if "::" in l}


if __name__ == "__main__":
    (va, a), (vb, b) = collect(sys.argv[1]), collect(sys.argv[2])
    rep = {"pytest_a": va, "pytest_b": vb, "n_a": len(a), "n_b": len(b), "only_a": sorted(a - b), "only_b": sorted(b - a)}
    rep["verdict"] = "PASS" if a == b and va != vb else ("ABSTAIN_SAME_VERSION" if va == vb else "FAIL")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("only_a", "only_b")} | {"diff": len(a ^ b)}))
    sys.exit(0 if rep["verdict"] == "PASS" else 1)
