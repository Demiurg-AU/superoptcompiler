"""PORT-02: no user-specific absolute paths; resolver behaviour under different HOMEs."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from runtime import paths

ROOT = Path(__file__).resolve().parents[1]
SRC_DIRS = ("runtime", "optimizer", "frontend", "verifier", "backend")


def test_no_user_home_literals_in_sources():
    hits = []
    for d in SRC_DIRS:
        for p in (ROOT / d).rglob("*.py"):
            for no, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if re.search(r"""["']/home/[A-Za-z0-9_.-]+/""", line):
                    hits.append(f"{p.relative_to(ROOT)}:{no}")
    assert not hits, hits


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for v in ("SUPEROPT_DATA_DIR", "SUPEROPT_EXPERIENCE_STORE", "SUPEROPT_MIRROR", "XDG_DATA_HOME"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_xdg_default_under_arbitrary_home(clean_env):
    assert paths.experience_store() == clean_env / ".local/share/superopt/self_learning_experience.jsonl"
    assert paths.mirror_root() == str(clean_env / ".local/share/superopt/cloud_mirror")


def test_existing_legacy_layout_is_kept(clean_env):
    legacy = clean_env / "SUPEROPT_SAVED_WORK" / "LATEST"
    legacy.mkdir(parents=True)
    (clean_env / "SUPEROPT_CLOUD_MIRROR").mkdir()
    assert paths.experience_store() == legacy / "self_learning_experience.jsonl"
    assert paths.mirror_root() == str(clean_env / "SUPEROPT_CLOUD_MIRROR")


def test_precedence_explicit_env_xdg(clean_env, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(clean_env / "x"))
    assert paths.experience_store() == clean_env / "x/superopt/self_learning_experience.jsonl"
    monkeypatch.setenv("SUPEROPT_DATA_DIR", str(clean_env / "d"))
    assert paths.experience_store() == clean_env / "d/self_learning_experience.jsonl"
    monkeypatch.setenv("SUPEROPT_EXPERIENCE_STORE", str(clean_env / "e.jsonl"))
    assert paths.experience_store() == clean_env / "e.jsonl"
    assert paths.experience_store(clean_env / "arg.jsonl") == clean_env / "arg.jsonl"
    monkeypatch.setenv("SUPEROPT_MIRROR", "remote:bucket")
    assert paths.mirror_root() == "remote:bucket"


def test_cloud_mirror_uses_resolver_from_other_cwd_and_home(tmp_path):
    """Runs in a child process with a fresh HOME and an unrelated working directory."""
    home, cwd = tmp_path / "h", tmp_path / "elsewhere"
    home.mkdir(); cwd.mkdir()
    code = ("import json,sys; sys.path.insert(0, %r)\n"
            "from runtime.cloud_mirror import CloudMirrorClient\n"
            "c = CloudMirrorClient(); print(json.dumps([c.raw_target, c.is_rclone]))" % str(ROOT))
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    target, rclone = __import__("json").loads(out.stdout)
    assert target == str(home / ".local/share/superopt/cloud_mirror") and rclone is False
