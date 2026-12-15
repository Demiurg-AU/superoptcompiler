"""C-01 F14-b guard: test ids must not depend on the pytest version.

pytest 9.2.0 replaces a parameter longer than ~100 characters by '<argname><index>'; 9.1.1 renders it.
Such ids change between versions and break frozen preregistration lists (F14, F14-b).
The cross-version comparison itself runs in CI: scripts/portability/check_id_stability.py (two pytest versions)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ids():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if "::" in l]


def test_no_duplicate_ids():
    ids = _ids()
    assert len(ids) == len(set(ids))


def test_stable_ids_of_f14b_present():
    ids = set(_ids())
    assert "tests/test_installer_cpu_v0182.py::test_cpuinfo_reject[text3-PROCESSOR_ID_INVALID]" in ids
    assert "tests/test_installer_cpu_v0182.py::test_bad_internal_manifest[manifest2]" in ids
