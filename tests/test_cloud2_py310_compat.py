"""CI-FIX-01: load_verified must work where hashlib.file_digest is absent (Python 3.10, ubuntu-22.04 CI).
Found in CI after C-14 (57 failures, AttributeError); the local host runs 3.13 and did not show it."""
import hashlib
import subprocess

import pytest

from runtime import verified_library as vl


def _so(tmp_path):
    c = tmp_path / "k.c"
    c.write_text("int f(void){return 41+1;}\n")
    so = tmp_path / "k.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
    return so


def test_load_verified_without_file_digest(tmp_path, monkeypatch):
    so = _so(tmp_path)
    digest = hashlib.sha256(so.read_bytes()).hexdigest()
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    assert vl._sha256_stream(open(so, "rb")) == digest
    assert vl.load_verified(so, digest).f() == 42


def test_wrong_digest_still_refused_without_file_digest(tmp_path, monkeypatch):
    so = _so(tmp_path)
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    with pytest.raises(RuntimeError, match="BACKEND_INTEGRITY_FAILURE"):
        vl.load_verified(so, "0" * 64)
