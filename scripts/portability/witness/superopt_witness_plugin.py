"""Witness pytest plugin (PORT-02d). Used ONLY by the witness harness, never in the regression runs.

Hooks the CALL of ctypes foreign functions (both CDLL attribute functions and CFUNCTYPE(address)
objects, as runtime/abi.py creates them), identifies the target with dladdr(), and depending on
WITNESS_MODE:
  record    - log load/call events, library sha256, and which ndarrays each call WROTE
  knockout  - do not call kernel symbols (return 0/None)                         -> witness K
  perturb   - call, then change one element (one the call actually changed) of the array written
              in role WITNESS_PERTURB_ROLES[nodeid] = "symbol#argN"                 -> witness M
Arrays are found (a) through data_as() pointers (_arr) and (b) PORT-02e F13: through a registry of
every view whose arr.ctypes.data was read (MLIR MemRef descriptors hold raw ints), reconstructed
with exact offset/shape/strides/dtype. Kernel calls are serialized in witness modes.
System libraries and Python extension modules are passed through untouched.
Events go to $WITNESS_LOG as JSON lines.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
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
_CALL_LOCK = threading.Lock()     # witness modes serialize kernel calls (F13-B): exact before/after diffs
_LOG_LOCK = threading.Lock()


def _install_numpy_registry():
    import weakref
    import numpy as np
    cls = type(np.zeros(1).ctypes)
    if getattr(cls, "_superopt_registry", False):
        return
    orig = cls.data

    def data(self):
        v = orig.fget(self)
        arr = getattr(self, "_arr", None)
        if v and isinstance(arr, np.ndarray) and arr.size:
            base = arr
            while isinstance(base.base, np.ndarray):
                base = base.base
            b0 = base.__array_interface__["data"][0]
            _views[v] = (weakref.ref(base), v - b0, arr.shape, arr.strides, arr.dtype)
        return v

    cls.data = property(data)
    cls._superopt_registry = True


def _view_at(addr):
    import numpy as np
    e = _views.get(addr)
    if e is None:
        return None
    bref, off, shape, strides, dtype = e
    base = bref()
    if base is None:
        return None
    try:
        return np.ndarray(shape, dtype=dtype, buffer=base, offset=off, strides=strides)
    except (TypeError, ValueError):
        return None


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


def _addresses(obj, depth=0, out=None):
    """Candidate data addresses reachable from a ctypes argument (pointers, byref(struct), ints)."""
    out = [] if out is None else out
    if depth > 4 or obj is None:
        return out
    arr = getattr(obj, "_arr", None)
    if arr is not None:
        out.append(("arr", arr))
    if isinstance(obj, ctypes._Pointer) or isinstance(obj, ctypes.c_void_p) or isinstance(obj, ctypes.c_char_p):
        v = ctypes.cast(obj, ctypes.c_void_p).value
        if v:
            out.append(("addr", v))
    elif isinstance(obj, ctypes.Structure):
        for name, *_ in obj._fields_:
            _addresses(getattr(obj, name), depth + 1, out)
    elif isinstance(obj, ctypes.Array):
        for x in obj[:16]:
            _addresses(x, depth + 1, out)
    elif type(obj).__name__ == "CArgObject":
        _addresses(getattr(obj, "_obj", None), depth + 1, out)
    elif isinstance(obj, int) and obj > 4096:
        out.append(("addr", obj))
    return out


def _arrays_for(args):
    """[(argpos, view)]: arrays reachable from the call arguments, one per memory region (address,
    shape, strides, dtype), keyed by the position of the argument through which they were reached."""
    import numpy as np
    found: dict = {}
    for pos, a in enumerate(args):
        for kind, v in _addresses(a):
            arr = v if kind == "arr" else _view_at(v)
            if isinstance(arr, np.ndarray) and arr.size:
                key = (arr.__array_interface__["data"][0], arr.shape, arr.strides, arr.dtype.str)
                if key not in found:
                    found[key] = [pos, arr, {pos}]
                else:
                    found[key][2].add(pos)
                    found[key][0] = min(found[key][0], pos)
    return sorted(((p, a, sorted(ps)) for p, a, ps in found.values()), key=lambda x: x[0])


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
        _log({"event": "call_begin", "lib": lib, "symbol": sym, "sha256": _sha(lib)})   # survives a crash in the call
        with _CALL_LOCK:                                   # F13-B: no concurrent writer during the diff
            entries = _arrays_for(args)
            arrays = [(p, a) for p, a, _ in entries]
            before = [a.copy() for _, a in arrays]
            res = orig_call(self, *args, **kw)
            written, roles, changed_at = [], [], {}
            for (pos, a), b in zip(arrays, before):
                if a.size > 1:
                    d = _changed(b, a)
                    if len(d):
                        written.append((pos, a))
                        roles.append(f"{sym}#arg{pos}")
                        changed_at[pos] = int(d[len(d) // 2])
            regions = {pos: _bounds(a) for pos, a in arrays}
            aliased = {(p, q) for _, _, ps in entries for p in ps for q in ps if p < q}          # same region
            aliased |= {(p, q) for p in regions for q in regions                               # overlapping regions
                        if p < q and regions[p][0] < regions[q][1] and regions[q][0] < regions[p][1]}
            aliased = sorted(aliased)
            perturbed, pinfo = [], []
            if MODE == "perturb":
                want = ROLES.get(_current["nodeid"])
                for (pos, a), role in zip(written, roles):
                    if role == want:
                        addr = _perturb(a, changed_at[pos])
                        lo, hi = regions[pos]
                        perturbed.append(role)
                        pinfo.append({"role": role, "index": changed_at[pos], "address": addr,
                                      "view_bounds": [int(lo), int(hi)], "inside_view": bool(lo <= addr < hi)})
        _log({"event": "call", "lib": lib, "symbol": sym, "sha256": _sha(lib), "written_roles": roles,
              "written_dtypes": [str(a.dtype) for _, a in written], "perturbed": perturbed,
              "perturbation": pinfo, "aliased_with": [[f"arg{p}", f"arg{q}"] for p, q in aliased],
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
    ctypes.CDLL = CDLL
    ctypes.CFUNCTYPE = CFUNCTYPE
    ctypes.cdll = ctypes.LibraryLoader(CDLL)


def pytest_runtest_setup(item):
    _current["nodeid"] = item.nodeid


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _current["nodeid"] = report.nodeid
        _log({"event": "outcome", "when": report.when, "outcome": report.outcome})
