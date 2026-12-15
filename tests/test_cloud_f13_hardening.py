"""C-04: F13 hardening (dtypes, strides, zero size, malformed/overflowing descriptors, threads, lifetime)
and ASan/UBSan over every universal-kernel op with exact-size buffers."""
import ctypes
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import superopt_witness_plugin as wp  # noqa: E402


class MemRef2D(ctypes.Structure):
    _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                ("sizes", ctypes.c_int64 * 2), ("strides", ctypes.c_int64 * 2)]


class MemRef1D(ctypes.Structure):
    _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                ("sizes", ctypes.c_int64 * 1), ("strides", ctypes.c_int64 * 1)]


@pytest.fixture
def reg():
    wp._install_numpy_registry()
    try:
        yield wp
    finally:
        wp._uninstall_numpy_registry()


@pytest.mark.parametrize("dt", ["int8", "uint8", "int16", "uint16", "int32", "int64", "float16", "float32", "float64", "bf16"])
def test_every_dtype_exact_extent(reg, dt):
    a = (np.zeros((5, 12), dtype=np.uint16) if dt == "bf16" else np.zeros((5, 12), dtype=dt))   # bf16 stored as uint16
    d = MemRef2D(a.ctypes.data, a.ctypes.data, 0, (5, 12), (12, 1))
    (e,), abst, _ = reg._arrays_and_abstain([ctypes.byref(d)])
    assert abst == [] and e[1].nbytes == a.nbytes and e[1].dtype == a.dtype and reg._bounds(e[1]) == reg._bounds(a)


@pytest.mark.parametrize("view", ["rev1d", "rev2d_step", "col_step3", "transpose"])
def test_negative_and_nonstandard_strides(reg, view):
    base = np.arange(96, dtype=np.float32).reshape(8, 12)
    v = {"rev1d": base.ravel()[::-1], "rev2d_step": base[::-1, ::2], "col_step3": base[:, ::3], "transpose": base.T}[view]
    got, why = reg._view_and_reason(v.ctypes.data)
    assert why is None and got.shape == v.shape and got.strides == v.strides and np.array_equal(got, v)
    assert np.shares_memory(got, base)
    d = (MemRef1D(v.ctypes.data, v.ctypes.data, 0, v.shape, (v.strides[0] // 4,)) if v.ndim == 1 else
         MemRef2D(v.ctypes.data, v.ctypes.data, 0, v.shape, tuple(s // 4 for s in v.strides)))
    (e,), abst, _ = reg._arrays_and_abstain([ctypes.byref(d)])
    assert abst == [] and np.array_equal(e[1], v)


def test_zero_size_is_explicit(reg):
    z = np.zeros((0, 4), dtype=np.float32)
    d = MemRef2D(z.ctypes.data, z.ctypes.data, 0, (0, 4), (4, 1))
    entries, abst, _ = reg._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {x["reason"] for x in abst} == {"ZERO_SIZE"}


def test_malformed_descriptor(reg):
    a = np.zeros((4, 4), dtype=np.float32)
    d = MemRef2D(a.ctypes.data, a.ctypes.data, 0, (-1, 4), (4, 1))
    entries, abst, _ = reg._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {x["reason"] for x in abst} == {"DESCRIPTOR_MALFORMED"}


def test_size_overflow_cannot_wrap(reg):
    a = np.zeros((4, 4), dtype=np.float64)
    d = MemRef2D(a.ctypes.data, a.ctypes.data, 0, (2 ** 62, 2 ** 62), (2 ** 62, 1))
    entries, abst, _ = reg._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {x["reason"] for x in abst} == {"DESCRIPTOR_EXCEEDS_OWNER"}


def test_concurrent_registration_and_resolution(reg):
    errors, bad = [], []

    def worker(seed):
        try:
            rng = np.random.default_rng(seed)
            keep = []
            for _ in range(250):
                a = rng.standard_normal((3, 7)).astype(np.float32)[:, ::2]
                keep.append(a)
                got = reg._view_at(a.ctypes.data)
                if got is None or not np.array_equal(got, a):
                    bad.append(seed)
        except Exception as e:      # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and not bad


def test_registered_view_never_escapes_its_base(reg):
    a = np.zeros(16, dtype=np.float64)
    v = a[4:12]
    addr = v.ctypes.data
    del v
    got = reg._view_at(addr)                                     # the base is alive: the view is still exact
    assert got is not None and got.size == 8 and np.shares_memory(got, a)
    del a, got
    import gc
    gc.collect()
    assert reg._view_and_reason(addr)[1] == "OWNER_DEAD"


def test_asan_ubsan_over_all_universal_kernels(tmp_path):
    out = tmp_path / "san.json"
    rc = subprocess.run([sys.executable, str(ROOT / "scripts/portability/sanitize_kernels.py"), str(out)],
                        capture_output=True, text=True, timeout=1800).returncode
    rep = json.loads(out.read_text())
    assert rep["verdict"] == "PASS" and rc == 0, rep.get("reports", rep)[:3] if isinstance(rep.get("reports"), list) else rep
    assert rep["negative_control"]["status"] == "SANITIZER_REPORT" and rep["cases"] >= 190


def test_negative_stride_running_below_the_owner_is_rejected(reg):
    a = np.zeros(8, dtype=np.float32)
    d = MemRef1D(a.ctypes.data, a.ctypes.data, 0, (4,), (-1,))          # a[0], a[-1], a[-2], a[-3]: before the buffer
    entries, abst, _ = reg._arrays_and_abstain([ctypes.byref(d)])
    assert entries == [] and {x["reason"] for x in abst} == {"DESCRIPTOR_EXCEEDS_OWNER"}
