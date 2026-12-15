"""C-16: Python access to verifier/rigorous_exp.c (built on first use, cached by source sha256 with a sidecar)."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent / "rigorous_exp.c"
FLAGS = ["-O2", "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC"]
REF_HALFWIDTH_MAX = 2.0 ** -48            # the softmax reference refuses a wider enclosure
_lib = None


def _build() -> Path:
    tag = hashlib.sha256(SRC.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    d = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "superopt" / "rigexp"
    d.mkdir(parents=True, exist_ok=True)
    so, side = d / f"librigexp-{tag}.so", d / f"librigexp-{tag}.sha256"
    if so.exists() and side.exists() and side.read_text().strip() == hashlib.sha256(so.read_bytes()).hexdigest():
        return so
    with tempfile.TemporaryDirectory(dir=d) as td:
        t = Path(td) / "l.so"
        subprocess.run(["cc", *FLAGS, str(SRC), "-o", str(t), "-lm"], check=True)
        (Path(td) / "s").write_text(hashlib.sha256(t.read_bytes()).hexdigest())
        os.replace(t, so)
        os.replace(Path(td) / "s", side)
    return so


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(str(_build()))
        D, F, P = ctypes.c_double, ctypes.c_float, ctypes.POINTER
        L.exp_enclose.argtypes = [D, P(D), P(D)]
        L.expf_exhaustive_rig.argtypes = [F, F, P(D), P(F), P(ctypes.c_uint64)]
        L.check_values_f32.argtypes = [P(F), P(F), ctypes.c_size_t, P(D), P(ctypes.c_size_t)]
        L.exp_mid.argtypes = [P(D), P(D), ctypes.c_size_t, P(D)]
        L.rig_ln2.argtypes = [P(D), P(D)]
        _lib = L
    return _lib


def enclose(t: float) -> tuple[float, float]:
    lo, hi = ctypes.c_double(), ctypes.c_double()
    if lib().exp_enclose(float(t), ctypes.byref(lo), ctypes.byref(hi)):
        raise ValueError(f"EXP_ENCLOSURE_OUT_OF_RANGE:{t}")
    return lo.value, hi.value


def exp_reference(t: np.ndarray) -> np.ndarray:
    """exp for the scalar_reference: enclosure midpoint, rigorous relative half-width checked <= 2^-48."""
    t = np.ascontiguousarray(t, dtype=np.float64)
    out = np.empty_like(t)
    hw = ctypes.c_double()
    P = ctypes.POINTER(ctypes.c_double)
    if t.size and lib().exp_mid(t.ctypes.data_as(P), out.ctypes.data_as(P), t.size, ctypes.byref(hw)):
        raise ValueError("EXP_ENCLOSURE_OUT_OF_RANGE")
    if t.size and not hw.value <= REF_HALFWIDTH_MAX:
        raise ArithmeticError(f"EXP_REFERENCE_ENCLOSURE_TOO_WIDE:{hw.value}")
    return out


def expf_exhaustive(lo: float, hi: float) -> dict:
    w, at, n = ctypes.c_double(), ctypes.c_float(), ctypes.c_uint64()
    if lib().expf_exhaustive_rig(lo, hi, ctypes.byref(w), ctypes.byref(at), ctypes.byref(n)):
        raise ValueError("EXP_ENCLOSURE_OUT_OF_RANGE")
    return {"max_rel_error": w.value, "at": at.value, "inputs": n.value}


def check_f32(t: np.ndarray, v: np.ndarray) -> tuple[float, int]:
    t = np.ascontiguousarray(t, np.float32)
    v = np.ascontiguousarray(v, np.float32)
    w, i = ctypes.c_double(), ctypes.c_size_t()
    P = ctypes.POINTER(ctypes.c_float)
    if lib().check_values_f32(t.ctypes.data_as(P), v.ctypes.data_as(P), t.size, ctypes.byref(w), ctypes.byref(i)):
        raise ValueError("EXP_ENCLOSURE_OUT_OF_RANGE")
    return w.value, i.value
