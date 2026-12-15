"""C-22: cross-platform matrix — evidence classes kept apart, edge sizes, ABI, numeric modes, multithreading."""
import ctypes
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from runtime import cross_platform as cp
from runtime import fpenv
from runtime.hw.contracts import Contract
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
import cross_matrix as cm  # noqa: E402

EVID = ROOT / "evidence/portability/CLOUD2/C-22/cross-matrix.json"
CLASSES = {"NATIVE_EXECUTED", "QEMU_EMULATED", "STATIC_ISA_ONLY", "NOT_TESTED"}
FE_UPWARD = 0x800


def _certified(tmp_path, op="fma", n=64, dtype="float32"):
    c = Contract("PROVEN_BOUNDED", eps_ulp=1e-5 if dtype == "float32" else 1e-12, reference="scalar_reference",
                 error_kind="abs")
    return select_and_build_universal_kernel(ComputeKernelSpec(name=f"c22_{op}", op=op, dtype=dtype, shape=(n,),
                                                               contract=c), tmp_path).compiled


def _inputs(k):
    return cp._inputs_and_call(k.spec)[2]


# ---- numeric modes ----

def test_rounding_mode_other_than_nearest_is_refused(tmp_path):
    k = _certified(tmp_path)
    x = _inputs(k)
    k.run_certified(x)
    m = ctypes.CDLL("libm.so.6")
    m.fesetround(FE_UPWARD)
    try:
        with pytest.raises(RuntimeError, match="NUMERIC_MODE_VIOLATION:ROUNDING_NOT_TO_NEAREST"):
            k.run_certified(x)
    finally:
        m.fesetround(0)
    k.run_certified(x)


@pytest.mark.parametrize("bit,name", [(1 << 15, "FTZ_SET"), (1 << 6, "DAZ_SET")])
def test_flush_to_zero_modes_are_refused(tmp_path, bit, name):
    import platform
    if platform.machine() != "x86_64":
        pytest.fail("MXCSR test written for x86-64 hosts")
    k = _certified(tmp_path)
    x = _inputs(k)
    L = fpenv.lib()
    L.fp_set_mxcsr_bits(bit, 0)
    try:
        with pytest.raises(RuntimeError, match=f"NUMERIC_MODE_VIOLATION:{name}"):
            k.run_certified(x)
    finally:
        L.fp_set_mxcsr_bits(0, bit)
    assert fpenv.check() == (True, "OK")
    k.run_certified(x)


def test_mode_is_checked_in_the_calling_thread(tmp_path):
    k = _certified(tmp_path)
    x = _inputs(k)
    seen = {}

    def worker():
        L = fpenv.lib()
        L.fp_set_mxcsr_bits(1 << 15, 0)
        try:
            k.run_certified(x)
            seen["r"] = "RAN"
        except RuntimeError as e:
            seen["r"] = str(e)
        finally:
            L.fp_set_mxcsr_bits(0, 1 << 15)
    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen["r"].startswith("NUMERIC_MODE_VIOLATION:FTZ_SET")
    k.run_certified(x)                                   # this thread was never changed


# ---- multithreading ----

@pytest.mark.parametrize("op,dtype", [("fma", "float32"), ("dot_product", "float64"), ("rmsnorm", "float32")])
def test_concurrent_runs_equal_single_thread_bit_for_bit(tmp_path, op, dtype):
    k = select_and_build_universal_kernel(cm.spec(op, dtype, 1031), tmp_path).compiled
    rng = np.random.default_rng(22)
    ins = [{"a": rng.uniform(-2, 2, 1031).astype(dtype), "b": rng.uniform(0.2, 2, 1031).astype(dtype),
            "c": rng.uniform(-2, 2, 1031).astype(dtype)} for _ in range(16)]
    single = [np.asarray(k.run(i)).copy() for i in ins]
    out = [None] * len(ins)

    def w(j):
        for _ in range(20):
            out[j] = np.asarray(k.run(ins[j])).copy()
    ts = [threading.Thread(target=w, args=(j,)) for j in range(len(ins))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for a, b in zip(single, out):
        assert a.tobytes() == b.tobytes()


# ---- classes, edge sizes, ABI ----

@pytest.mark.parametrize("n", [1, 2, 3, 15, 16, 17, 33])
@pytest.mark.parametrize("op", ["fma", "dot_product"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_edge_sizes(tmp_path, n, op, dtype):
    for p in ("scalar_c", "avx2_generic"):
        c = cm.native_cell(op, dtype, n, p, tmp_path / p)
        assert c["class"] == "NATIVE_EXECUTED" and c["status"] == "PASS", c
        assert c["elf"]["e_machine"] == 62 and c["elf"]["class"] == 2


@pytest.mark.parametrize("target", cm.TARGETS)
@pytest.mark.parametrize("n", [1, 17])
def test_cross_cells_are_emulated_never_native(tmp_path, target, n):
    c = cm.cross_cell("fma", "float32", n, target, tmp_path)
    if c["class"] == "NOT_TESTED" and "CROSS_TARGET_ISA_NOT_EMITTED" in c.get("reason", ""):
        import re                                                   # same rule as test_cloud_cross_platform:
        from runtime.toolchain_contract import evaluate_toolchain_contract   # only clang < 18 may refuse (RVV)
        m = re.search(r"clang version (\d+)", evaluate_toolchain_contract()["tools"]["clang"].get("version_banner") or "")
        assert m and int(m.group(1)) < 18, c
        return
    assert c["class"] == "QEMU_EMULATED" and c["status"] == "PASS" and c["abi_ok"], c
    st, why, _ = cp.native_execute_and_compare(cm.spec("fma", "float32", n), target, tmp_path / "nat")
    assert st == "ABSTAIN" and "HOST_ARCH_MISMATCH" in why     # an emulated run is never offered as native


def test_full_matrix_evidence():
    rep = json.loads(EVID.read_text())
    cells = rep["cells"]
    assert len(cells) == len(cm.OPS) * len(cm.DTYPES) * len(cm.SIZES) * (len(cm.PROFILES) + len(cm.TARGETS))
    for c in cells:
        assert c["class"] in CLASSES and isinstance(c["proof"], bool), c
        assert c.get("status") != "FAIL", c
        if c["class"] in ("NOT_TESTED", "STATIC_ISA_ONLY"):
            assert c.get("reason"), c
        if c["arch"] != "x86_64":
            assert c["class"] != "NATIVE_EXECUTED"
        if c["class"] == "QEMU_EMULATED" or c["class"] == "STATIC_ISA_ONLY":
            assert c["abi_ok"], c
    assert {c["n"] for c in cells} == set(cm.SIZES)
