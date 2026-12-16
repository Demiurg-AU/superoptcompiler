"""AUD-P3-02/03/04: verifier results are judged by exit code AND output; rejections are classified."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier import cpc_check as C  # noqa: E402
from verifier import ir_translation_validator as V  # noqa: E402

LL = "define i32 @f(i32 %x) {\n  %y = add i32 %x, %x\n  ret i32 %y\n}\n"
LL_BAD = "define i32 @f(i32 %x) {\n  %y = shl i32 %x, 2\n  ret i32 %y\n}\n"


def _fake_alive(tmp_path, correct, incorrect, rc=0):
    f = tmp_path / f"alive-{correct}-{incorrect}-{rc}"
    f.write_text("#!/bin/sh\nprintf 'Summary:\\n  %d correct transformations\\n  %d incorrect transformations\\n"
                 "  0 failed-to-prove transformations\\n  0 Alive2 errors\\n' " f"{correct} {incorrect}\nexit {rc}\n")
    f.chmod(0o755)
    return f


def _pair(tmp_path, bad=False):
    a, b = tmp_path / "a.ll", tmp_path / "b.ll"
    a.write_text(LL)
    b.write_text(LL_BAD if bad else LL)
    return a, b


# ---------------- AUD-P3-02 Alive2 ----------------

def test_ten_incorrect_transformations_is_not_read_as_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("ALIVE", str(_fake_alive(tmp_path, 0, 10, rc=0)))
    r = V.verify_llvm_ir_pass_with_alive2(*_pair(tmp_path))
    assert r["verdict"] == "FAIL" and r["exit_zero_with_mismatch"] is True and r["summary"]["incorrect"] == 10


def test_exit_zero_with_a_mismatch_is_a_fail(tmp_path, monkeypatch):
    monkeypatch.setenv("ALIVE", str(_fake_alive(tmp_path, 0, 1, rc=0)))
    assert V.verify_llvm_ir_pass_with_alive2(*_pair(tmp_path))["verdict"] == "FAIL"


def test_nonzero_exit_never_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("ALIVE", str(_fake_alive(tmp_path, 1, 0, rc=1)))
    assert V.verify_llvm_ir_pass_with_alive2(*_pair(tmp_path))["verdict"] != "PASS"


def test_missing_alive_is_abstain_not_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("ALIVE", str(tmp_path / "nope"))
    assert V.verify_llvm_ir_pass_with_alive2(*_pair(tmp_path))["verdict"] == "ABSTAIN"


def test_real_alive_tv_reports_the_mismatch_with_exit_zero(tmp_path, monkeypatch):
    exe = ROOT / "toolchain/alive-tv"
    assert exe.is_file(), "toolchain/alive-tv missing: run scripts/portability/prepare_assets.py (not a skip)"
    monkeypatch.setenv("ALIVE", str(exe))
    assert V.verify_llvm_ir_pass_with_alive2(*_pair(tmp_path))["verdict"] == "PASS"
    r = V.verify_llvm_ir_pass_with_alive2(*_pair(tmp_path, bad=True))
    assert r["verdict"] == "FAIL" and r["exit_code"] == 0 and r["exit_zero_with_mismatch"] is True


# ---------------- AUD-P3-03/04 ethos ----------------

@pytest.mark.parametrize("rc,line,trust,ext,cls", [
    (0, "correct", 0, "EXTERNAL_CORRECT", None),
    (0, "correct", 3, "EXTERNAL_INCOMPLETE", None),
    (0, "incomplete", 0, "EXTERNAL_INCOMPLETE", None),
    (1, "correct", 0, "EXTERNAL_ERROR", "CHECKER_ABORT"),          # text says correct, exit code does not
    (-6, "correct", 0, "EXTERNAL_ERROR", "CHECKER_ABORT"),
    (-9, "", 0, "EXTERNAL_ERROR", "CHECKER_ABORT"),
    (0, "", 0, "EXTERNAL_ERROR", "CHECKER_ABORT"),
    (-6, "Error: p.cpc:19.19: The assumption @p2 was not part of the referenced assertions", 0, "EXTERNAL_ERROR", "PROOF_BINDING_REJECTED"),
    (-6, "Error: p.cpc:95.18: Could not find proof rule contraction", 0, "EXTERNAL_ERROR", "PROOF_REJECTED"),
    (-6, "Error: p.cpc:56.0: Expected SMT-LIBv2 term, got `` (EOF).", 0, "EXTERNAL_ERROR", "PROOF_MALFORMED"),
])
def test_ethos_classification_uses_exit_code_and_text(rc, line, trust, ext, cls):
    r = C.classify_ethos(rc, line, trust)
    assert r["external"] == ext and r["rejection_class"] == cls


Q = "(declare-fun x () Int)\n(assert (> x 5))\n(assert (< x 3))\n(check-sat)\n"


def _proof(q):
    w = subprocess.run([sys.executable, "-c", C._WORKER], input=q, capture_output=True, text=True, check=True)
    return json.loads(w.stdout.strip().splitlines()[-1])["proof"]


def test_live_ethos_rejections_are_classified():
    assert C.ethos() is not None, "ethos missing (scripts/portability/build_ethos.sh; not a skip)"
    p = _proof(Q)
    ok = C.check_proof(p, Q)
    assert ok["external"] == "EXTERNAL_CORRECT" and ok["ethos_exit_code"] == 0
    b = C.check_proof(p, Q.replace("(< x 3)", "(< x 4)"))
    assert b["rejection_class"] == "PROOF_BINDING_REJECTED" and b["ethos_exit_code"] != 0
    assert C.check_proof(p.replace("resolution", "contraction", 1), Q)["rejection_class"] == "PROOF_REJECTED"
    assert C.check_proof(p[: len(p) // 2], Q)["rejection_class"] == "PROOF_MALFORMED"
