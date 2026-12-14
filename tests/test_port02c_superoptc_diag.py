"""PORT-02c: superoptc must say WHY it exits 3; checks and exit code unchanged."""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sandbox(tmp: Path, *, alive: bool, venv: bool, venv_ok: bool = True) -> Path:
    r = tmp / "root"
    (r / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "superoptc", r / "superoptc")
    shutil.copy(ROOT / "scripts/environment.sh", r / "scripts/environment.sh")
    if alive:
        (r / "toolchain").mkdir()
        a = r / "toolchain/alive-tv"
        a.write_text("#!/bin/sh\nexit 0\n")
        a.chmod(0o755)
    if venv:
        (r / ".venv/bin").mkdir(parents=True)
        py = r / ".venv/bin/python"
        # a python that fails the provenance check (as a missing/changed toolchain would)
        py.write_text("#!/bin/sh\necho 'RuntimeError: TOOLCHAIN_DRIFT:MISSING_OR_INVALID:clang-22' >&2\nexit 1\n"
                      if not venv_ok else "#!/bin/sh\nexit 0\n")
        py.chmod(0o755)
    return r


def _run(r: Path):
    return subprocess.run(["bash", str(r / "superoptc"), "--version"], capture_output=True, text=True,
                          env={"HOME": os.environ.get("HOME", "/tmp")})


def test_missing_alive_names_cause(tmp_path):
    p = _run(_sandbox(tmp_path, alive=False, venv=True))
    assert p.returncode == 3 and "ENV_CHECK_FAILED:ALIVE_TV_MISSING" in p.stderr


def test_missing_venv_names_cause(tmp_path):
    p = _run(_sandbox(tmp_path, alive=True, venv=False))
    assert p.returncode == 3 and "ENV_CHECK_FAILED:VENV_MISSING" in p.stderr


def test_provenance_failure_names_cause_and_keeps_inner_error(tmp_path):
    p = _run(_sandbox(tmp_path, alive=True, venv=True, venv_ok=False))
    assert p.returncode == 3
    assert "ENV_CHECK_FAILED:PROVENANCE" in p.stderr and "TOOLCHAIN_DRIFT:MISSING_OR_INVALID" in p.stderr


def test_checks_not_weakened_order_and_exit_code(tmp_path):
    """Both missing: the first check (alive) still decides, exit code still 3, nothing executed after."""
    p = _run(_sandbox(tmp_path, alive=False, venv=False))
    assert p.returncode == 3 and "ALIVE_TV_MISSING" in p.stderr and "VENV_MISSING" not in p.stderr


def test_real_repo_states_cause():
    p = subprocess.run([str(ROOT / "superoptc"), "--version"], capture_output=True, text=True)
    if p.returncode == 3:
        assert "ENV_CHECK_FAILED:" in p.stderr
