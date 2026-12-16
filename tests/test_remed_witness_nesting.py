"""AUD-P3-10: the witness plugin under nested kernel calls (Python -> C -> Python -> native) and under threads.

Each scenario runs pytest with the plugin in a subprocess with a hard timeout, as the harness does."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUG = ROOT / "scripts" / "portability" / "witness"

C_SRC = r"""
#include <unistd.h>
#include <stdatomic.h>
typedef void (*cb_t)(void);
void inner_add(double *a, int lo, int hi){ for (int i = lo; i < hi; i++) a[i] += 1.0; }
void outer_wrap(cb_t cb, double *a){ cb(); }                       /* all writes happen in the nested call */
void outer_mixed(cb_t cb, double *a){ cb(); a[0] = 42.0; }          /* nested writes + one own write */
void rec_set(cb_t cb, double *a, int i){ if (cb) cb(); a[i] = 42.0; }   /* re-entered with the SAME symbol */
static atomic_int active, peak;
void busy(double *a, int n){
  int v = atomic_fetch_add(&active, 1) + 1; int p = atomic_load(&peak);
  while (v > p && !atomic_compare_exchange_weak(&peak, &p, v)) {}
  for (int i = 0; i < n; i++) a[i] += 1.0;
  usleep(20000);
  atomic_fetch_sub(&active, 1);
}
int peak_active(void){ return atomic_load(&peak); }
"""

TEST_SRC = r'''
import ctypes, os, threading, numpy as np
L = ctypes.CDLL(os.environ["NEST_LIB"])
P = ctypes.POINTER(ctypes.c_double)
CB = ctypes.CFUNCTYPE(None)
L.outer_wrap.argtypes = [CB, P]; L.outer_mixed.argtypes = [CB, P]
L.inner_add.argtypes = [P, ctypes.c_int, ctypes.c_int]; L.busy.argtypes = [P, ctypes.c_int]
L.rec_set.argtypes = [CB, P, ctypes.c_int]

def _run(fn):
    a = np.zeros(8)
    c = CB(lambda: L.inner_add(a.ctypes.data_as(P), 1, 8))
    fn(c, a.ctypes.data_as(P))
    return a

def test_wrap():
    assert (_run(L.outer_wrap)[1:] == 1).all()

def test_mixed():
    a = _run(L.outer_mixed)
    assert a[0] == 42.0 and (a[1:] == 1).all()

def test_recursive_same_symbol():
    a = np.zeros(8)
    c = CB(lambda: L.rec_set(CB(), a.ctypes.data_as(P), 5))
    L.rec_set(c, a.ctypes.data_as(P), 2)
    assert a[2] == 42.0 and a[5] == 42.0

def test_threads():
    bufs = [np.zeros(4) for _ in range(2)]
    def work(b):
        for _ in range(5):
            L.busy(b.ctypes.data_as(P), 4)
    ts = [threading.Thread(target=work, args=(b,)) for b in bufs]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("PEAK", L.peak_active())
    assert all((b == 5).all() for b in bufs)
'''


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("nest")
    (d / "k.c").write_text(C_SRC)
    so = d / "libnestk.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O1", str(d / "k.c"), "-o", str(so)], check=True)
    (d / "test_scen.py").write_text(TEST_SRC)
    return d, so


def _scenario(lib, test, mode="record", roles=None, plugin=True, timeout=60):
    d, so = lib
    log = d / f"w-{test}-{mode}-{os.getpid()}-{len(list(d.iterdir()))}.jsonl"
    env = {**os.environ, "NEST_LIB": str(so), "WITNESS_MODE": mode, "WITNESS_LOG": str(log),
           "PYTHONPATH": f"{PLUG}:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1"}
    if roles:
        env["WITNESS_PERTURB_ROLES"] = json.dumps(roles)
    cmd = [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=20"]
    cmd += (["-p", "superopt_witness_plugin"] if plugin else []) + [f"{d / 'test_scen.py'}::{test}"]
    try:
        r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"WITNESS_HANG:{test}:{mode}: {(e.stdout or b'')[-400:]!r}")
    ev = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    return r, [e for e in ev if e["event"] in ("call", "call_begin")]


def test_nested_call_does_not_deadlock_and_is_counted_once(lib):
    r, ev = _scenario(lib, "test_wrap")
    assert r.returncode == 0, r.stdout[-600:]
    calls = {e["symbol"]: e for e in ev if e["event"] == "call"}
    assert calls["inner_add"]["depth"] == 1 and calls["inner_add"]["parent"] == "outer_wrap"
    assert calls["inner_add"]["written_roles"] == ["inner_add#arg0"]
    # the same 7 elements are NOT also credited to the wrapper
    assert calls["outer_wrap"]["written_roles"] == [] and calls["outer_wrap"]["nested_written"] == ["outer_wrap#arg1"]
    assert calls["outer_wrap"]["nested_calls"] == ["inner_add"]


def test_own_writes_of_the_outer_call_are_still_recorded(lib):
    r, ev = _scenario(lib, "test_mixed")
    assert r.returncode == 0, r.stdout[-600:]
    calls = {e["symbol"]: e for e in ev if e["event"] == "call"}
    assert calls["inner_add"]["written_roles"] == ["inner_add#arg0"]
    assert calls["outer_mixed"]["written_roles"] == ["outer_mixed#arg1"]       # a[0] = 42 is its own computation


def test_independent_threads_stay_serialized(lib):
    r, _ = _scenario(lib, "test_threads")
    assert r.returncode == 0 and "PEAK 1" in r.stdout, r.stdout[-400:]


def test_control_without_the_plugin_threads_do_overlap(lib):
    # proves the serialization test can see concurrency at all
    r, _ = _scenario(lib, "test_threads", plugin=False)
    assert r.returncode == 0 and "PEAK 2" in r.stdout, r.stdout[-400:]


def test_perturb_is_applied_once_per_call_stack(lib):
    d, _ = lib
    node = f"{d / 'test_scen.py'}::test_wrap"
    nid = "test_scen.py::test_wrap"
    r, ev = _scenario(lib, "test_wrap", mode="perturb", roles={nid: "inner_add#arg0", node: "inner_add#arg0"})
    pert = [p for e in ev if e["event"] == "call" for p in e.get("perturbed", [])]
    assert pert == ["inner_add#arg0"], (pert, r.stdout[-300:])
    assert r.returncode != 0                                    # the perturbation is seen by the assertion
    r, ev = _scenario(lib, "test_wrap", mode="perturb", roles={nid: "outer_wrap#arg1", node: "outer_wrap#arg1"})
    assert [p for e in ev if e["event"] == "call" for p in e.get("perturbed", [])] == []   # nothing of its own
    assert r.returncode == 0


def test_perturb_once_even_when_the_same_role_recurs(lib):
    # rec_set re-enters itself: both levels own one element under the SAME role; only one may be perturbed
    d, _ = lib
    roles = {f"{d / 'test_scen.py'}::test_recursive_same_symbol": "rec_set#arg1",
             "test_scen.py::test_recursive_same_symbol": "rec_set#arg1"}
    r, ev = _scenario(lib, "test_recursive_same_symbol", mode="perturb", roles=roles)
    calls = [e for e in ev if e["event"] == "call"]
    assert [e["written_roles"] for e in calls] == [["rec_set#arg1"], ["rec_set#arg1"]]
    assert sum(len(e.get("perturbed", [])) for e in calls) == 1, calls
    assert r.returncode != 0


def test_knockout_of_the_outer_call_short_circuits_the_nested_one(lib):
    r, ev = _scenario(lib, "test_wrap", mode="knockout")
    assert [(e["symbol"], e.get("knocked_out")) for e in ev] == [("outer_wrap", True)]
    assert r.returncode != 0                                    # the wrapped computation did not happen
