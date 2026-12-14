"""PORT-02d: the execution-witness chain must ACCEPT a genuine kernel and REJECT every
counterfeit (auditor + developer counterexamples). Synthetic AVX2 kernels (required prefix
"avx2"), so this runs on every x86-64 runner. NOT evidence of production-kernel execution."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import harness  # noqa: E402

F = "tests/witness_fixtures/wf_cases.py"
FF = "tests/witness_fixtures/wf_fault.py"
REQ = ["B", "L", "C", "I", "K", "M", "N"]
EXPECT = {
    "test_genuine": ("WITNESSED", {}),
    "test_genuine_via_cfunctype_address": ("WITNESSED", {}),          # runtime/abi.py call pattern
    "test_loaded_not_called": ("FAILED", {"C": "FAIL"}),
    "test_called_result_ignored": ("FAILED", {"K": "FAIL", "M": "FAIL"}),
    "test_side_effect_only": ("FAILED", {"K": "PASS", "M": "FAIL"}),   # F07: knock-out fooled, M catches
    "test_symbol_without_required_isa": ("FAILED", {"I": "FAIL"}),
    "test_scalar_tail_only": ("FAILED", {"I": "FAIL"}),
}


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    assert shutil.which("gdb") and shutil.which("gcc") and shutil.which("objdump"), "needs gdb, gcc, objdump"
    out = tmp_path_factory.mktemp("wit")
    r = harness.run(ROOT, [f"{F}::{n}" for n in EXPECT], ("avx2",), out)
    r.update(harness.run(ROOT, [f"{FF}::test_reached_but_faults"], ("avx2",), out / "fault"))
    return r


@pytest.mark.parametrize("case", list(EXPECT))
def test_witness_verdicts(rows, case):
    want, specific = EXPECT[case]
    w = rows[f"{F}::{case}"]["witness"]
    # guard against VACUOUS rejection: the test itself must have run and passed normally, so a
    # FAILED verdict comes from the specific witness, not from a broken harness/environment
    assert w["N"] == "PASS" and w["L"] == "PASS", ("harness/environment broken, not a witness result", w)
    assert harness.verdict(w, REQ) == want, w
    for k, v in specific.items():
        assert w[k] == v, (k, w)


def test_reached_but_faulted_is_not_executed(rows):
    """F08: breakpoint reached, single step does not reach the next instruction -> REACHED_ONLY."""
    r = rows[f"{FF}::test_reached_but_faults"]
    assert r["witness"]["C"] == "PASS", ("call not observed: harness broken", r["witness"])
    st = [s["status"] for s in r["gdb"]["symbols"].values()]
    assert r["witness"]["I"] == "FAIL" and "REACHED_ONLY" in st and "EXECUTED" not in st


def test_genuine_evidence_is_specific(rows):
    r = rows[f"{F}::test_genuine"]
    ev = [s for s in r["gdb"]["symbols"].values() if s["status"] == "EXECUTED"][0]["evidence"]
    assert "ymm" in ev["insn"] and ev["symbol"] == "k_add" and int(ev["next_pc"], 16) > int(ev["addr"], 16)
    assert r["lib_sha256"] and r["written_roles"] == ["k_add#arg2"]


def test_isa_by_encoding_not_by_register_name(rows):
    """F08: the I witness uses the gas-oracle requirement of each instruction, not 'zmm in text':
    the AVX2 kernel is accepted for prefix avx2 and REJECTED for prefix avx512."""
    r = harness.run(ROOT, [f"{F}::test_genuine"], ("avx512",), Path(rows[f"{F}::test_genuine"]["libraries"][0]).parent / "x512")
    assert list(r.values())[0]["witness"]["I"] == "FAIL"


def test_missing_gdb_is_not_tested_never_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(harness.shutil, "which", lambda n: None if n == "gdb" else shutil.which(n))
    r = harness.run(ROOT, [f"{F}::test_genuine"], ("avx2",), tmp_path)
    w = list(r.values())[0]["witness"]
    assert w["I"] == "NOT_TESTED" and harness.verdict(w, REQ) == "PASS_SCOPED"

def test_f10_isa_breakdown_and_f13_memref2d():
    import ctypes, numpy as np
    from scripts.portability.witness.superopt_witness_plugin import _arrays_for

    def _classify(ins: str) -> str:
        low = ins.strip().lower()
        mnem = low.split()[0] if low.split() else ""
        if any(mnem.startswith(p) for p in ("vmovdqu", "vmovdqa", "vmovupd", "vmovups", "vmovnt", "vscatter", "vpmov")):
            if low.endswith(")") or "scatter" in mnem:
                return "ISA_OUTPUT_STORE"
        if any(mnem.startswith(p) for p in ("vadd", "vsub", "vmul", "vdiv", "vfmadd", "vpmull", "vpternlog")):
            return "ISA_COMPUTATION"
        return "ISA_EXECUTION"

    assert _classify("vfmadd231pd %zmm1, %zmm2, %zmm3") == "ISA_COMPUTATION"
    assert _classify("vmovdqu64 %zmm5, 0x0(%rbp,%r10,8)") == "ISA_OUTPUT_STORE"
    assert _classify("vmovdqu64 0x0(%rbp,%r10,8), %zmm5") == "ISA_EXECUTION"

    class _FakeMemRef2D(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.c_void_p),
            ("aligned", ctypes.c_void_p),
            ("offset", ctypes.c_int64),
            ("sizes", ctypes.c_int64 * 2),
            ("strides", ctypes.c_int64 * 2),
        ]

    arr = np.zeros((16, 16), dtype=np.uint64)
    ptr = arr.ctypes.data_as(ctypes.c_void_p)
    desc = _FakeMemRef2D(ptr, ptr, 0, (16, 16), (16, 1))
    views = _arrays_for([ctypes.byref(desc)])
    assert len(views) == 1 and views[0][0] == 0 and views[0][1].nbytes == 16 * 16 * 8
