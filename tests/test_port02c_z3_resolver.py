"""PORT-02c: Z3 CLI resolver + negative controls (wrong path, fake/broken solvers)."""
import shutil
import stat
from pathlib import Path

import pytest

import verifier.ir_verify as V
from superopt import parse
import ast


def _ir(text):
    from optimizer.machine import emit_llvm  # noqa: PLC0415
    return emit_llvm(parse(ast.parse(text, mode="eval")))


def _fake(tmp: Path, name: str, version: str, answer: str) -> str:
    p = tmp / name
    p.write_text(f"#!/bin/sh\nif [ \"$1\" = \"-version\" ]; then echo '{version}'; exit 0; fi\n"
                 f"cat >/dev/null; echo {answer}\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


@pytest.fixture(autouse=True)
def _clear_cache():
    V._validate_z3.cache_clear()
    yield
    V._validate_z3.cache_clear()


REAL = shutil.which("z3") or (V.LEGACY_Z3 if Path(V.LEGACY_Z3).exists() else None)


def test_real_solver_resolves_and_verifies(monkeypatch):
    assert REAL, "a z3 executable is required by this suite (pip z3-solver or distro package)"
    monkeypatch.delenv("SUPEROPT_Z3", raising=False)
    r = V.resolve_z3()
    assert r["ok"] and r["version"]
    assert V.verify_ir(_ir("(x*2)&511"), _ir("(x+x)&511"))["verdict"] == "PASS"
    assert V.verify_ir(_ir("x+1"), _ir("x"))["verdict"] == "FAIL"


def test_explicit_path_wins(monkeypatch):
    monkeypatch.setenv("SUPEROPT_Z3", REAL)
    r = V.resolve_z3()
    assert r["ok"] and r["source"] == "SUPEROPT_Z3"


def test_wrong_path_abstains(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPEROPT_Z3", str(tmp_path / "nope"))
    out = V.verify_ir(_ir("x+1"), _ir("x"))
    assert out["verdict"] == "ABSTAIN" and out["reason"] == "Z3_NOT_FOUND"


def test_invalid_explicit_is_not_overridden_by_valid_path(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPEROPT_Z3", str(tmp_path / "nope"))
    assert REAL and V.resolve_z3()["ok"] is False


@pytest.mark.parametrize("answer,reason", [("unsat", "Z3_SELFTEST_FAILED:expected_sat"),
                                           ("sat", "Z3_SELFTEST_FAILED:expected_unsat"),
                                           ("unknown", "Z3_SELFTEST_FAILED:expected_unsat")])
def test_lying_solver_abstains_never_passes(monkeypatch, tmp_path, answer, reason):
    """An always-'unsat' solver would make every (even wrong) rewrite PASS."""
    monkeypatch.setenv("SUPEROPT_Z3", _fake(tmp_path, "z3", "Z3 version 4.13.0 - 64 bit", answer))
    out = V.verify_ir(_ir("x+1"), _ir("x"))
    assert out["verdict"] == "ABSTAIN" and out["reason"] == reason


def test_non_z3_executable_abstains(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPEROPT_Z3", _fake(tmp_path, "cvc5", "This is cvc5 version 1.2", "unsat"))
    out = V.verify_ir(_ir("x+1"), _ir("x"))
    assert out["verdict"] == "ABSTAIN" and out["reason"] == "Z3_INVALID_VERSION_OUTPUT"


def test_not_executable_abstains(monkeypatch, tmp_path):
    p = tmp_path / "z3"
    p.write_text("#!/bin/sh\n")
    p.chmod(0o644)
    monkeypatch.setenv("SUPEROPT_Z3", str(p))
    assert V.resolve_z3()["reason"] == "Z3_NOT_EXECUTABLE"


def test_no_solver_anywhere_abstains(monkeypatch):
    monkeypatch.delenv("SUPEROPT_Z3", raising=False)
    monkeypatch.setattr(V.shutil, "which", lambda name: None)
    monkeypatch.setattr(V, "LEGACY_Z3", "/nonexistent/z3")
    out = V.verify_ir(_ir("x+1"), _ir("x"))
    assert out["verdict"] == "ABSTAIN" and out["reason"] == "Z3_NOT_FOUND"


def test_result_records_solver_identity(monkeypatch):
    monkeypatch.delenv("SUPEROPT_Z3", raising=False)
    out = V.verify_ir(_ir("(x*2)&511"), _ir("(x+x)&511"))
    assert out["solver"]["path"] and out["solver"]["version"] and out["solver"]["source"] in ("PATH", "LEGACY_PATH")
