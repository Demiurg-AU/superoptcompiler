"""Witness pytest plugin (PORT-02d). Used ONLY by the witness harness, never in the regression runs.

Hooks the CALL of ctypes foreign functions (both CDLL attribute functions and CFUNCTYPE(address)
objects, as runtime/abi.py creates them), identifies the target with dladdr(), and depending on
WITNESS_MODE:
  record    - log load/call events, library sha256, and which ndarrays each call WROTE
  knockout  - do not call kernel symbols (return 0/None)                         -> witness K
  perturb   - call, then change one element of every ndarray written in role
              WITNESS_PERTURB_ROLES[nodeid] = "symbol#argpos"                       -> witness M
System libraries and Python extension modules are passed through untouched.
Events go to $WITNESS_LOG as JSON lines.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os

MODE = os.environ.get("WITNESS_MODE", "record")
LOG = os.environ.get("WITNESS_LOG", "/tmp/witness.jsonl")
ROLES = json.loads(os.environ.get("WITNESS_PERTURB_ROLES", "{}"))
_ORIG_CDLL = ctypes.CDLL
_ORIG_CFUNCTYPE = ctypes.CFUNCTYPE
_current = {"nodeid": None}
_sha_cache: dict[str, str] = {}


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
    ev["nodeid"] = _current["nodeid"]
    with open(LOG, "a") as f:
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
    """[(argpos, ndarray)] written-candidate arrays, one per data address, keyed by the position
    of the call argument through which it was reached (stable across runs, unlike addresses)."""
    import numpy as np
    per_pos = [(pos, _addresses(a)) for pos, a in enumerate(args)]
    want: dict[int, int] = {}
    found: dict[int, tuple[int, object]] = {}
    for pos, cands in per_pos:
        for k, v in cands:
            if k == "arr" and isinstance(v, np.ndarray) and v.size:
                d = v.ctypes.data
                if d not in found or pos < found[d][0]:
                    found[d] = (pos, v)
            elif k == "addr":
                want.setdefault(v, pos)
    missing = {a: p for a, p in want.items() if a not in found}
    if missing:
        for o in gc.get_objects():
            if isinstance(o, np.ndarray) and o.size > 0:
                try:
                    d = o.ctypes.data
                    if d in missing and o.flags["C_CONTIGUOUS"] and (d not in found or o.nbytes > found[d][1].nbytes):
                        found[d] = (missing[d], o)
                except Exception:   # noqa: BLE001
                    pass
    return sorted(found.values(), key=lambda x: x[0])


def _perturb(a):
    import numpy as np
    flat = a.reshape(-1)
    i = flat.size // 2
    v = flat[i]
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating):
        flat[i] = 0.0 if not np.isfinite(v) else v + max(1.0, abs(float(v.real if np.iscomplexobj(v) else v)))
    elif a.dtype == np.bool_:
        flat[i] = not v
    else:
        flat[i] = v + 1


def _hooked_call(orig_call):
    def __call__(self, *args, **kw):
        lib, sym = _resolve(ctypes.cast(self, ctypes.c_void_p).value)
        if not is_kernel_library(lib):
            return orig_call(self, *args, **kw)
        if MODE == "knockout":
            _log({"event": "call", "lib": lib, "symbol": sym, "sha256": _sha(lib), "knocked_out": True})
            return None if getattr(self, "restype", None) is None else 0
        _log({"event": "call_begin", "lib": lib, "symbol": sym, "sha256": _sha(lib)})   # survives a crash in the call
        arrays = _arrays_for(args)
        before = [a.tobytes() for _, a in arrays]
        res = orig_call(self, *args, **kw)
        written = [(pos, a) for (pos, a), b in zip(arrays, before) if a.size > 1 and a.tobytes() != b]
        roles = [f"{sym}#arg{pos}" for pos, _ in written]
        perturbed = []
        if MODE == "perturb":
            want = ROLES.get(_current["nodeid"])
            for (pos, a), role in zip(written, roles):
                if role == want:
                    _perturb(a)
                    perturbed.append(role)
        _log({"event": "call", "lib": lib, "symbol": sym, "sha256": _sha(lib), "written_roles": roles,
              "written_dtypes": [str(a.dtype) for _, a in written], "perturbed": perturbed})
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
    ctypes.CDLL = CDLL
    ctypes.CFUNCTYPE = CFUNCTYPE
    ctypes.cdll = ctypes.LibraryLoader(CDLL)


def pytest_runtest_setup(item):
    _current["nodeid"] = item.nodeid


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _current["nodeid"] = report.nodeid
        _log({"event": "outcome", "when": report.when, "outcome": report.outcome})
