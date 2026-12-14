"""INT F13 (integration/port02e): safe MemRef output-buffer recognition.

Witness chain on production MemRef field names for every emitted element size, plus negative controls:
unknown pointer, dead owner, descriptor beyond its owner, overlapping buffers, reconstruction outside the
base buffer, data_as stored in a struct field, and a disabled registry (self-test must fail -> no M=PASS).
Memory is never read or written by an assumed element size."""
import ctypes
import gc
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import harness  # noqa: E402
import superopt_witness_plugin as wp  # noqa: E402

F = "tests/witness_fixtures/wf_int_f13.py"
DT_CASES = ["test_dtype_int8", "test_dtype_uint16", "test_dtype_int32", "test_dtype_float32", "test_dtype_float64"]
CASES = DT_CASES + ["test_data_as_in_struct_field", "test_rowslice_uint16", "test_result_ignored_int8"]


class MemRef2D(ctypes.Structure):
    _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                ("sizes", ctypes.c_int64 * 2), ("strides", ctypes.c_int64 * 2)]


def _calls(out):
    calls = {}
    for log in sorted(out.glob("*.jsonl")):
        for line in log.read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "call":
                calls.setdefault((log.stem, e["nodeid"].split("::")[-1]), []).append(e)
    return calls


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    assert shutil.which("gdb") and shutil.which("gcc"), "needs gdb and gcc"
    out = tmp_path_factory.mktemp("f13")
    rows = harness.run(ROOT, [f"{F}::{c}" for c in CASES], ("avx2",), out)
    sel = [json.loads(x) for x in (out / "record.jsonl").read_text().splitlines()
           if json.loads(x).get("event") == "registry_selftest"]
    return rows, _calls(out), sel


@pytest.fixture
def registry():
    wp._install_numpy_registry()
    try:
        yield wp
    finally:
        wp._uninstall_numpy_registry()


# ---- end to end (harness: record, knockout, perturb) ----

def test_registry_selftest_passes_in_witness_runs(run):
    assert run[2] and all(s["ok"] for s in run[2]), run[2]


@pytest.mark.parametrize("case", DT_CASES + ["test_data_as_in_struct_field", "test_rowslice_uint16"])
def test_written_buffer_found_and_perturbation_detected(run, case):
    row = run[0][f"{F}::{case}"]
    w = row["witness"]
    assert w["N"] == "PASS" and w["C"] == "PASS", ("harness/environment broken", w)
    assert row["written_roles"] == [f"k_{case.split('_')[-1] if case.startswith('test_dtype') else ('int32' if 'data_as' in case else 'uint16')}#arg2"]
    assert w["M"] == "PASS", w
    assert row["abstain"] == [], row["abstain"]


@pytest.mark.parametrize("case", DT_CASES)
def test_dtype_and_perturbation_inside_registered_view(run, case):
    dt = case.split("_")[-1]
    rec = run[1][("record", case)][0]
    assert rec["written_dtypes"] == [dt]
    p = [x for c in run[1][("perturb-0", case)] for x in c["perturbation"]]
    assert p and all(x["inside_view"] for x in p)


def test_descriptor_diagnostic_is_recorded_without_dereference(run):
    rec = run[1][("record", "test_dtype_int8")][0]
    d = [x for x in rec["descriptors"] if x["arg"] == 2]
    assert d and d[0]["sizes"] == [4, 64] and d[0]["strides"] == [64, 1]


def test_result_ignored_is_rejected(run):
    w = run[0][f"{F}::test_result_ignored_int8"]["witness"]
    assert w["N"] == "PASS" and w["M"] == "FAIL"


def test_disabled_registry_never_yields_m_pass(tmp_path, monkeypatch):
    """Negative control: registry off -> self-test fails -> perturbation ABSTAINs -> M is NOT_TESTED, never PASS."""
    monkeypatch.setenv("WITNESS_DISABLE_REGISTRY", "1")
    rows = harness.run(ROOT, [f"{F}::test_dtype_int32", f"{F}::test_data_as_in_struct_field"], ("avx2",), tmp_path)
    sel = [json.loads(x) for x in (tmp_path / "record.jsonl").read_text().splitlines()
           if json.loads(x).get("event") == "registry_selftest"]
    assert sel and not any(s["ok"] for s in sel)
    for t, row in rows.items():
        assert row["witness"]["M"] != "PASS", (t, row["witness"])


# ---- unit level negative controls (no kernel call) ----

def test_unknown_pointer_abstains(registry):
    buf = (ctypes.c_double * 8)()                       # memory numpy never handed out
    addr = ctypes.addressof(buf)
    d = MemRef2D(addr, addr, 0, (2, 4), (4, 1))
    entries, abstain, _ = registry._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {a["reason"] for a in abstain} == {"UNKNOWN_POINTER"}


def test_dead_owner_abstains(registry):
    a = np.zeros((4, 4))
    addr = a.ctypes.data
    d = MemRef2D(addr, addr, 0, (4, 4), (4, 1))
    del a
    gc.collect()
    entries, abstain, _ = registry._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {x["reason"] for x in abstain} == {"OWNER_DEAD"}


def test_descriptor_beyond_owner_abstains(registry):
    a = np.zeros((4, 8), dtype=np.int16)
    addr = a.ctypes.data
    d = MemRef2D(addr, addr, 0, (8, 8), (8, 1))         # claims 8 rows of a 4-row owner
    entries, abstain, _ = registry._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {x["reason"] for x in abstain} == {"DESCRIPTOR_EXCEEDS_OWNER"}
    ok = MemRef2D(addr, addr, 0, (4, 8), (8, 1))
    entries2, abstain2, _ = registry._arrays_and_abstain([ctypes.byref(ok)])
    assert len(entries2) == 1 and abstain2 == []


@pytest.mark.parametrize("dt", ["int8", "uint16", "int32", "float32", "float64"])
def test_view_extent_is_exact_per_dtype(registry, dt):
    """B's defect: 768 B assumed for every 6x16 array. Here the region is exactly the array."""
    a = np.zeros((6, 16), dtype=dt)
    addr = a.ctypes.data
    d = MemRef2D(addr, addr, 0, (6, 16), (16, 1))
    (entry,), abstain, _ = registry._arrays_and_abstain([ctypes.byref(d)])
    assert abstain == [] and entry[1].nbytes == a.nbytes and np.shares_memory(entry[1], a)
    lo, hi = registry._bounds(entry[1])
    assert (lo, hi) == registry._bounds(a)


def test_overlapping_buffers_are_one_region_per_view(registry):
    a = np.zeros((8, 8), dtype=np.float32)
    top, mid = a[0:5], a[3:8]
    d1, d2 = (MemRef2D(v.ctypes.data, v.ctypes.data, 0, v.shape, (8, 1)) for v in (top, mid))
    entries, abstain, _ = registry._arrays_and_abstain([ctypes.byref(d1), ctypes.byref(d2)])
    assert abstain == [] and len(entries) == 2
    b = [registry._bounds(e[1]) for e in entries]
    assert b[0][0] < b[1][1] and b[1][0] < b[0][1]      # overlap is visible to the aliasing check


def test_reconstruction_outside_base_is_rejected(registry):
    import weakref
    a = np.zeros(4)
    addr = a.ctypes.data
    registry._views[addr] = (weakref.ref(a), 0, (10,), (8,), a.dtype)   # forged entry larger than the owner
    view, why = registry._view_and_reason(addr)
    assert view is None and why == "BOUNDS_REJECTED"


def test_data_as_in_struct_field_found_through_registry(registry):
    a = np.arange(12, dtype=np.int32).reshape(3, 4)
    p = a.ctypes.data_as(ctypes.c_void_p)
    d = MemRef2D(p, p, 0, (3, 4), (4, 1))
    (entry,), abstain, _ = registry._arrays_and_abstain([ctypes.byref(d)])
    assert abstain == [] and entry[1].dtype == np.int32 and np.shares_memory(entry[1], a)


def test_selftest_detects_missing_registry(monkeypatch):
    monkeypatch.setenv("WITNESS_DISABLE_REGISTRY", "1")
    wp._uninstall_numpy_registry()
    wp._install_numpy_registry()
    try:
        assert wp.registry_selftest()["ok"] is False
    finally:
        wp._uninstall_numpy_registry()
        wp._SELFTEST.update({"ok": None})
