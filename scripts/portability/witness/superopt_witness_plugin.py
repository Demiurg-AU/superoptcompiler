"""Witness pytest plugin (PORT-02d). Used ONLY by the witness harness, never in the regression runs.

Hooks the CALL of ctypes foreign functions (both CDLL attribute functions and CFUNCTYPE(address)
objects, as runtime/abi.py creates them), identifies the target with dladdr(), and depending on
WITNESS_MODE:
  record    - log load/call events, library sha256, and which ndarrays each call WROTE
  knockout  - do not call kernel symbols (return 0/None)                         -> witness K
  perturb   - call, then change one element (one the call actually changed) of the array written
              in role WITNESS_PERTURB_ROLES[nodeid] = "symbol#argN"                 -> witness M
Arrays are found (a) through data_as() pointers (_arr) and (b) PORT-02e F13: through a registry of
every view whose arr.ctypes.data or arr.ctypes.data_as() was read (MLIR MemRef descriptors hold raw
ints), reconstructed with exact offset/shape/strides/dtype. Kernel calls are serialized in witness modes.
INT F13 (integration/port02e): memory is never read or written by an assumed element size. A pointer
that cannot be tied to a live registered view, a reconstruction refused by numpy's bounds check, or a
MemRef descriptor reaching outside the registered owner is recorded as an explicit ABSTAIN and is not
perturbed. A registry self-test runs at start; if it fails, every perturbation ABSTAINs.
System libraries and Python extension modules are passed through untouched.
Events go to $WITNESS_LOG as JSON lines.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import threading

MODE = os.environ.get("WITNESS_MODE", "record")
LOG = os.environ.get("WITNESS_LOG", "/tmp/witness.jsonl")
ROLES = json.loads(os.environ.get("WITNESS_PERTURB_ROLES", "{}"))
_ORIG_CDLL = ctypes.CDLL
_ORIG_CFUNCTYPE = ctypes.CFUNCTYPE
_current = {"nodeid": None}
_sha_cache: dict[str, str] = {}
# PORT-02e F13: address -> (weakref(base ndarray), byte offset, shape, strides, dtype) of every view whose
# data address the code read via arr.ctypes.data. MemRef descriptors carry only raw ints and numeric
# ndarrays are not gc-tracked, so they cannot be found afterwards; the view itself may die at once (C[r0:r1]).
_views: dict = {}
# F13-B: witness modes serialize kernel calls (exact before/after diffs). AUD-P3-10: REENTRANT - a kernel call may
# re-enter Python (C callback, embedded interpreter) and call another kernel on the SAME thread; a plain Lock
# deadlocked there (owner run of tests/test_p7.py::test_adapter_failures_and_boundary). Other threads still wait.
_CALL_LOCK = threading.RLock()
_TLS = threading.local()          # AUD-P3-10: per-thread stack of active kernel-call frames
_LOG_LOCK = threading.Lock()


_SELFTEST: dict = {"ok": None}


def _register(arr, v):
    import weakref
    import numpy as np
    if v and isinstance(arr, np.ndarray):          # C-04: zero-size arrays registered too (-> ZERO_SIZE, not UNKNOWN)
        base = arr
        while isinstance(base.base, np.ndarray):
            base = base.base
        b0 = base.__array_interface__["data"][0]
        _views[v] = (weakref.ref(base), v - b0, arr.shape, arr.strides, arr.dtype)


def _install_numpy_registry():
    import numpy as np
    if os.environ.get("WITNESS_DISABLE_REGISTRY") == "1":      # negative control only
        return
    cls = type(np.zeros(1).ctypes)
    if getattr(cls, "_superopt_registry", False):
        return
    orig = cls.data
    orig_as = cls.data_as

    def data(self):
        v = orig.fget(self)
        _register(getattr(self, "_arr", None), v)
        return v

    def data_as(self, obj):                 # INT F13: a data_as pointer stored in a struct field loses _arr
        p = orig_as(self, obj)
        _register(getattr(self, "_arr", None), orig.fget(self))
        return p

    cls.data = property(data)
    cls.data_as = data_as
    cls._superopt_registry = True
    cls._superopt_orig = (orig, orig_as)


def _uninstall_numpy_registry():
    """Restore numpy (used by unit tests that install the registry inside a normal pytest session)."""
    import numpy as np
    cls = type(np.zeros(1).ctypes)
    if getattr(cls, "_superopt_registry", False):
        cls.data, cls.data_as = cls._superopt_orig
        cls._superopt_registry = False
    _views.clear()


def _view_and_reason(addr):
    """(view, None) or (None, ABSTAIN reason). Never touches memory outside a live registered owner."""
    import numpy as np
    e = _views.get(addr)
    if e is None:
        return None, "UNKNOWN_POINTER"
    bref, off, shape, strides, dtype = e
    base = bref()
    if base is None:
        return None, "OWNER_DEAD"
    if 0 in shape:
        return None, "ZERO_SIZE"
    try:
        return np.ndarray(shape, dtype=dtype, buffer=base, offset=off, strides=strides), None
    except (TypeError, ValueError):
        return None, "BOUNDS_REJECTED"


def _view_at(addr):
    return _view_and_reason(addr)[0]


def registry_selftest() -> dict:
    """INT F13: prove the registry works in THIS numpy before any witness relies on it."""
    import gc
    import numpy as np
    checks = {}
    a = np.arange(48, dtype=np.int16).reshape(6, 8)
    v = a[1:4, ::2]
    addr = v.ctypes.data
    got = _view_at(addr)
    checks["data_view_exact"] = bool(got is not None and got.shape == v.shape and got.strides == v.strides
                                     and np.shares_memory(got, a) and np.array_equal(got, v))
    p = a[3:].ctypes.data_as(ctypes.c_void_p).value
    got2 = _view_at(p)
    checks["data_as_registered"] = bool(got2 is not None and got2.shape == (3, 8) and np.shares_memory(got2, a))
    b = np.zeros(7)
    db = b.ctypes.data
    del b
    gc.collect()
    checks["dead_owner_abstains"] = _view_and_reason(db)[1] in ("OWNER_DEAD", "UNKNOWN_POINTER") and _view_at(db) is None
    checks["unknown_pointer_abstains"] = _view_and_reason(0x10)[1] == "UNKNOWN_POINTER"
    for k in (addr, p, db):
        _views.pop(k, None)
    ok = all(checks.values())
    import numpy
    _SELFTEST.update({"ok": ok, "checks": checks, "numpy": numpy.__version__})
    return dict(_SELFTEST)


class _DlInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]


_libdl = _ORIG_CDLL(None)
_dladdr = _libdl.dladdr
_dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
_dladdr.restype = ctypes.c_int


def _resolve(addr: int):
    info = _DlInfo()
    if not addr or not _dladdr(addr, ctypes.byref(info)):
        return None, None
    lib = info.dli_fname.decode() if info.dli_fname else None
    sym = info.dli_sname.decode() if info.dli_sname else None
    if sym is None and info.dli_fbase:
        sym = f"+0x{addr - info.dli_fbase:x}"
    return lib, sym


def is_kernel_library(lib: str | None) -> bool:
    if not lib:
        return False
    real = os.path.realpath(lib)
    return not (real.startswith(("/lib", "/usr/", "/opt/conda")) or "site-packages" in real
                or "dist-packages" in real or "python3" in os.path.basename(real))


def _log(ev: dict):
    ev.setdefault("nodeid", _current["nodeid"])
    with _LOG_LOCK, open(LOG, "a") as f:
        f.write(json.dumps(ev) + "\n")


def _sha(lib: str) -> str | None:
    if lib not in _sha_cache:
        try:
            with open(lib, "rb") as f:
                _sha_cache[lib] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            return None
    return _sha_cache[lib]


_DESC_FIELDS = {"aligned": ("aligned",), "offset": ("offset", "off"), "sizes": ("sizes", "size"),
                "strides": ("strides", "stride")}
_PTR_FIELD_TYPES = (ctypes.c_void_p, ctypes.c_char_p)


def _descriptor(obj):
    """B's MemRef struct reading, kept as a DIAGNOSTIC: integer fields only, nothing is dereferenced."""
    names = {f[0]: f[1] for f in getattr(obj, "_fields_", ())}
    pick = {}
    for k, alts in _DESC_FIELDS.items():
        n = next((a for a in alts if a in names), None)
        if n is None:
            return None
        pick[k] = n
    try:
        al = getattr(obj, pick["aligned"])
        al = al if isinstance(al, int) else ctypes.cast(al, ctypes.c_void_p).value
        return {"aligned": int(al or 0), "offset": int(getattr(obj, pick["offset"])),
                "sizes": [int(x) for x in getattr(obj, pick["sizes"])],
                "strides": [int(x) for x in getattr(obj, pick["strides"])]}
    except (TypeError, ValueError):
        return None


def _addresses(obj, depth=0, out=None, descs=None):
    """Candidate data addresses reachable from a ctypes argument (pointers, byref(struct), ints).
    Kinds: arr (data_as pointer with _arr), ptr (pointer-typed value or pointer-typed struct field),
    addr (a large plain int - may be a size, so never an ABSTAIN by itself)."""
    out = [] if out is None else out
    if depth > 4 or obj is None:
        return out
    arr = getattr(obj, "_arr", None)
    if arr is not None:
        out.append(("arr", arr))
    if isinstance(obj, ctypes._Pointer) or isinstance(obj, ctypes.c_void_p) or isinstance(obj, ctypes.c_char_p):
        v = ctypes.cast(obj, ctypes.c_void_p).value
        if v:
            out.append(("ptr", v))
    elif isinstance(obj, ctypes.Structure):
        d = _descriptor(obj)
        if d is not None and descs is not None:
            descs.append(d)
        for name, ftype, *_ in obj._fields_:
            val = getattr(obj, name)
            if isinstance(val, int) and val > 4096 and isinstance(ftype, type) and issubclass(ftype, _PTR_FIELD_TYPES):
                out.append(("ptr", val))
            else:
                _addresses(val, depth + 1, out, descs)
    elif isinstance(obj, ctypes.Array):
        for x in obj[:16]:
            _addresses(x, depth + 1, out, descs)
    elif type(obj).__name__ == "CArgObject":
        _addresses(getattr(obj, "_obj", None), depth + 1, out, descs)
    elif isinstance(obj, int) and obj > 4096:
        out.append(("addr", obj))
    return out


def _descriptor_fits(d, view) -> bool:
    """Does the MemRef descriptor stay inside the registered owner? Element size comes from the
    REGISTERED dtype, never from the descriptor's pointer type."""
    isz = view.itemsize
    base = view
    while isinstance(base.base, __import__("numpy").ndarray):
        base = base.base
    b0 = base.__array_interface__["data"][0]
    lo_e = d["offset"] + sum(min(0, (s - 1) * st) for s, st in zip(d["sizes"], d["strides"]) if s > 0)
    hi_e = d["offset"] + sum(max(0, (s - 1) * st) for s, st in zip(d["sizes"], d["strides"]) if s > 0)
    if any(s <= 0 for s in d["sizes"]):
        return True                                  # empty descriptor touches nothing
    lo, hi = d["aligned"] + lo_e * isz, d["aligned"] + (hi_e + 1) * isz
    return b0 <= lo and hi <= b0 + base.nbytes


def _arrays_and_abstain(args):
    """([(argpos, view, positions)], [abstain records], [descriptors])."""
    import numpy as np
    found: dict = {}
    abstain, descs_all = [], []
    sizes: list = []                       # INT F16: element counts of every reachable array, empty ones included
    for pos, a in enumerate(args):
        descs: list = []
        cands = _addresses(a, descs=descs)
        bad = set()
        for d in descs:
            descs_all.append(dict(d, arg=pos))
            if any(x < 0 for x in d["sizes"]):                     # C-04
                bad.add(d["aligned"])
                abstain.append({"arg": pos, "address": d["aligned"], "reason": "DESCRIPTOR_MALFORMED"})
                continue
            view = _view_at(d["aligned"])
            if view is not None and not _descriptor_fits(d, view):
                bad.add(d["aligned"])
                abstain.append({"arg": pos, "address": d["aligned"], "reason": "DESCRIPTOR_EXCEEDS_OWNER"})
        for kind, v in cands:
            if kind == "arr":
                arr = v
            else:
                if v in bad:
                    continue
                arr, why = _view_and_reason(v)
                if arr is None and kind == "ptr" and v not in (x["address"] for x in abstain):
                    abstain.append({"arg": pos, "address": v, "reason": why})
            if isinstance(arr, np.ndarray):
                sizes.append((int(arr.size), int(arr.itemsize)))
            if isinstance(arr, np.ndarray) and arr.size:
                key = (arr.__array_interface__["data"][0], arr.shape, arr.strides, arr.dtype.str)
                if key not in found:
                    found[key] = [pos, arr, {pos}]
                else:
                    found[key][2].add(pos)
                    found[key][0] = min(found[key][0], pos)
    # a pointer that was unknown at one level but found through _arr elsewhere is not an abstain
    known = {a.__array_interface__["data"][0] for _, a, _ in found.values()}
    abstain = [x for x in abstain if x["address"] not in known or x["reason"] == "DESCRIPTOR_EXCEEDS_OWNER"]
    entries = sorted(((p, a, sorted(ps)) for p, a, ps in found.values()), key=lambda x: x[0])
    _last_sizes[:] = sizes
    return entries, abstain, descs_all


_last_sizes: list = []


def _arrays_for(args):
    """[(argpos, view, positions)]: arrays reachable from the call arguments, one per memory region
    (address, shape, strides, dtype), keyed by the position of the argument through which they were reached."""
    return _arrays_and_abstain(args)[0]


def _bounds(a):
    import numpy as np
    f = np.lib.array_utils.byte_bounds if hasattr(np.lib, "array_utils") else np.byte_bounds
    return f(a)


def _changed(old, new):
    import numpy as np
    neq = old != new
    if np.issubdtype(new.dtype, np.floating):
        neq &= ~(np.isnan(old) & np.isnan(new))
    return np.flatnonzero(neq)


def _addresses_of(a, flat_idx):
    """byte addresses of the elements of view `a` at C-order flat indices (any strides)."""
    import numpy as np
    if len(flat_idx) == 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.unravel_index(np.asarray(flat_idx), a.shape)
    off = sum(np.asarray(i, dtype=np.int64) * int(st) for i, st in zip(idx, a.strides))
    return int(a.__array_interface__["data"][0]) + off


def _perturb(a, i):
    """Change element i (C-order index of the VIEW; works for non-contiguous views). Returns its address."""
    import numpy as np
    idx = np.unravel_index(i, a.shape)
    v = a[idx]
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating):
        a[idx] = 0.0 if not np.isfinite(v) else v + max(1.0, abs(float(v.real if np.iscomplexobj(v) else v)))
    elif a.dtype == np.bool_:
        a[idx] = not v
    else:
        a[idx] = v + 1
    return int(a.__array_interface__["data"][0] + sum(int(k) * st for k, st in zip(idx, a.strides)))


def _hooked_call(orig_call):
    def __call__(self, *args, **kw):
        lib, sym = _resolve(ctypes.cast(self, ctypes.c_void_p).value)
        if not is_kernel_library(lib):
            return orig_call(self, *args, **kw)
        if MODE == "knockout":
            _log({"event": "call", "lib": lib, "symbol": sym, "sha256": _sha(lib), "knocked_out": True})
            return None if getattr(self, "restype", None) is None else 0
        stack = getattr(_TLS, "stack", None)
        if stack is None:
            stack = _TLS.stack = []
        depth = len(stack)
        parent = stack[-1]["symbol"] if stack else None
        _log({"event": "call_begin", "lib": lib, "symbol": sym, "sha256": _sha(lib),   # survives a crash in the call
              "depth": depth, "parent": parent})
        frame = {"symbol": sym, "nested_addrs": [], "nested_calls": [], "perturbed_below": False}
        with _CALL_LOCK:                                   # F13-B: no concurrent writer during the diff
            entries, abstain, descs = _arrays_and_abstain(args)
            _last_sizes_call = list(_last_sizes)
            arrays = [(p, a) for p, a, _ in entries]
            before = [a.copy() for _, a in arrays]
            stack.append(frame)
            try:
                res = orig_call(self, *args, **kw)
            finally:
                stack.pop()
            import numpy as _np
            nested = _np.concatenate(frame["nested_addrs"]) if frame["nested_addrs"] else None
            written, roles, changed_at, nested_written, own_addrs = [], [], {}, [], []
            for (pos, a), b in zip(arrays, before):
                if a.size > 1:
                    d = _changed(b, a)
                    if len(d):
                        addrs = _addresses_of(a, d)
                        if nested is not None:     # AUD-P3-10: elements an inner call already wrote count there only
                            own = ~_np.isin(addrs, nested)
                            if not own.any():
                                nested_written.append(f"{sym}#arg{pos}")
                                continue
                            d, addrs = d[own], addrs[own]
                        written.append((pos, a))
                        roles.append(f"{sym}#arg{pos}")
                        changed_at[pos] = int(d[len(d) // 2])
                        own_addrs.append(addrs)
            regions = {pos: _bounds(a) for pos, a in arrays}
            aliased = {(p, q) for _, _, ps in entries for p in ps for q in ps if p < q}          # same region
            aliased |= {(p, q) for p in regions for q in regions                               # overlapping regions
                        if p < q and regions[p][0] < regions[q][1] and regions[q][0] < regions[p][1]}
            aliased = sorted(aliased)
            perturbed, pinfo = [], []
            if MODE == "perturb" and not frame["perturbed_below"]:   # AUD-P3-10: at most once per call stack
                want = ROLES.get(_current["nodeid"])
                for (pos, a), role in zip(written, roles):
                    if role == want and not _SELFTEST.get("ok"):
                        abstain.append({"arg": pos, "reason": "REGISTRY_SELFTEST_FAILED", "role": role})
                    elif role == want:
                        addr = _perturb(a, changed_at[pos])
                        _link_views.append(a)
                        lo, hi = regions[pos]
                        perturbed.append(role)
                        pinfo.append({"role": role, "index": changed_at[pos], "address": addr,
                                      "view_bounds": [int(lo), int(hi)], "inside_view": bool(lo <= addr < hi)})
            if stack:                                  # report to the enclosing call (same thread)
                up = stack[-1]
                up["nested_addrs"].extend(own_addrs)
                if frame["nested_addrs"]:
                    up["nested_addrs"].extend(frame["nested_addrs"])
                up["nested_calls"].append(sym)
                up["perturbed_below"] = up["perturbed_below"] or bool(perturbed) or frame["perturbed_below"]
        if MODE == "record":
            _link_views.extend(a for _, a in written)
        _log({"event": "call", "lib": lib, "symbol": sym, "sha256": _sha(lib), "written_roles": roles,
              "depth": depth, "parent": parent, "nested_calls": frame["nested_calls"],
              "nested_written": nested_written,
              "written_dtypes": [str(a.dtype) for _, a in written], "perturbed": perturbed,
              "perturbation": pinfo, "aliased_with": [[f"arg{p}", f"arg{q}"] for p, q in aliased],
              "abstain": abstain, "descriptors": descs, "registry_ok": _SELFTEST.get("ok"),
              "elements": {"written_max": max((int(a.size) for _, a in written), default=None),
                           "written_itemsize": max((int(a.itemsize) for _, a in written), default=None),
                           "args": list(_last_sizes_call),
                           "descriptor_elements": [int(__import__("math").prod(d["sizes"])) for d in descs]},
              "serialized": True})
        return res
    return __call__


def _hook_class(cls):
    if getattr(cls, "_superopt_hooked", False):
        return cls
    ns = {"__call__": _hooked_call(cls.__call__), "_superopt_hooked": True}
    for k in ("_flags_", "_restype_", "_argtypes_"):     # ctypes metaclass requires them on the subclass
        if k in cls.__dict__ or hasattr(cls, k):
            ns[k] = getattr(cls, k)
    return type(cls.__name__, (cls,), ns)


class CDLL(_ORIG_CDLL):
    def __init__(self, name, *a, **k):
        super().__init__(name, *a, **k)
        self._FuncPtr = _hook_class(self._FuncPtr)
        if name and is_kernel_library(str(name)):
            _log({"event": "load", "lib": os.path.realpath(str(name)), "sha256": _sha(str(name))})


def CFUNCTYPE(restype, *argtypes, **kw):
    return _hook_class(_ORIG_CFUNCTYPE(restype, *argtypes, **kw))


def pytest_configure(config):
    _install_numpy_registry()
    if MODE in ("perturb", "record"):
        _install_numeric_probe()
    _log({"event": "registry_selftest", **registry_selftest()})
    ctypes.CDLL = CDLL
    ctypes.CFUNCTYPE = CFUNCTYPE
    ctypes.cdll = ctypes.LibraryLoader(CDLL)


def pytest_runtest_setup(item):
    _current["nodeid"] = item.nodeid
    _link_views.clear()                  # C-05
    _numeric_checks.clear()


_failure_site: dict = {}
_link_views: list = []               # C-05: perturbed (perturb mode) or written (record mode) buffers of the current test
_numeric_checks: list = []           # C-05: numpy comparisons seen in the current test
_REPO = os.path.realpath(os.environ.get("WITNESS_REPO", os.getcwd()))
_NUMERIC_NAMES = ("array_equal", "array_equiv", "allclose", "isclose")
_TESTING_NAMES = ("assert_allclose", "assert_array_equal", "assert_array_almost_equal", "assert_equal",
                  "assert_array_less", "assert_almost_equal", "assert_array_max_ulp")


def _linked(args) -> bool:
    import numpy as np
    for x in args:
        if isinstance(x, np.ndarray):
            for p in _link_views:
                if np.may_share_memory(x, p) and np.shares_memory(x, p):
                    return True
    return False


def _install_numeric_probe():
    """C-05: record numpy comparisons (call site, linked to a perturbed buffer, failed) in perturb mode."""
    import numpy as np
    import numpy.testing as npt
    if getattr(np, "_superopt_probe", False):
        return

    def wrap(mod, name, testing):
        orig = getattr(mod, name)

        def w(*a, **k):
            f = sys._getframe(1)
            fn_ = os.path.realpath(f.f_code.co_filename)
            rec = {"fn": name, "file": os.path.relpath(fn_, _REPO) if fn_.startswith(_REPO + os.sep) else "<external>", "line": f.f_lineno, "linked": _linked(list(a) + list(k.values()))}
            try:
                r = orig(*a, **k)
            except AssertionError:
                rec["failed"] = True
                _numeric_checks.append(rec)
                raise
            if not testing:
                rec["failed"] = bool(r is False or (isinstance(r, np.ndarray) and r.size and not bool(r.all())) or r is np.False_)
            else:
                rec["failed"] = False
            _numeric_checks.append(rec)
            return r
        w.__wrapped__ = orig
        setattr(mod, name, w)
    for n in _NUMERIC_NAMES:
        wrap(np, n, False)
    for n in _TESTING_NAMES:
        if hasattr(npt, n):
            wrap(npt, n, True)
    np._superopt_probe = True


def pytest_runtest_makereport(item, call):
    """INT F11: where did the test fail? Last traceback entry inside the test's own file."""
    if call.when != "call" or call.excinfo is None:
        return
    site = {"exc": call.excinfo.type.__name__, "file": None, "line": None, "repo_site": None}
    try:
        tf = os.path.realpath(str(item.path))
        for entry in call.excinfo.traceback:
            rp = os.path.realpath(str(entry.path))
            if rp == tf:
                site["file"], site["line"] = str(item.path), entry.lineno + 1     # 1-based
            if (rp.startswith(_REPO + os.sep) and "site-packages" not in rp
                    and rp != os.path.realpath(__file__)):                  # not the probe wrapper itself        # C-05: deepest repo frame
                site["repo_site"] = {"file": os.path.relpath(rp, _REPO), "line": entry.lineno + 1}
    except Exception as e:   # noqa: BLE001
        site["error"] = str(e)[:120]
    _failure_site[item.nodeid] = site


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _current["nodeid"] = report.nodeid
        ev = {"event": "outcome", "when": report.when, "outcome": report.outcome}
        if report.when == "call" and report.nodeid in _failure_site:
            ev["failure_site"] = _failure_site[report.nodeid]
        if report.when == "call" and MODE in ("perturb", "record"):
            ev["numeric_checks"] = _numeric_checks[-50:]
        _log(ev)
