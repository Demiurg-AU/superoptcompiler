"""C-22: floating-point environment of the CALLING thread, checked before a certified run.

Every bound derived in this project assumes IEEE-754 round-to-nearest-even with subnormals honoured (no FTZ/DAZ).
The environment is per thread and can be changed by any library the process loads, so it is read in the same
thread, immediately before the certified kernel runs. A tiny C helper reads fegetround() and, on x86-64, MXCSR
(FTZ = bit 15, DAZ = bit 6); on aarch64, FPCR.FZ (bit 24)."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

_SRC = r"""
#include <fenv.h>
int fp_round(void) { return fegetround() == FE_TONEAREST ? 0 : 1; }
int fp_flush(void) {
#if defined(__x86_64__)
  unsigned int m; __asm__ volatile("stmxcsr %0" : "=m"(m));
  return ((m >> 15) & 1) | (((m >> 6) & 1) << 1);
#elif defined(__aarch64__)
  unsigned long f; __asm__ volatile("mrs %0, fpcr" : "=r"(f));
  return (int)((f >> 24) & 1);
#else
  return 0;
#endif
}
int fp_set_mxcsr_bits(unsigned int set, unsigned int clear) {
#if defined(__x86_64__)
  unsigned int m; __asm__ volatile("stmxcsr %0" : "=m"(m)); m = (m | set) & ~clear;
  __asm__ volatile("ldmxcsr %0" : : "m"(m)); return 0;
#else
  (void)set; (void)clear; return -1;
#endif
}
"""
_lib = None


def lib():
    global _lib
    if _lib is None:
        tag = hashlib.sha256(_SRC.encode()).hexdigest()[:16]
        d = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "superopt" / "fpenv"
        d.mkdir(parents=True, exist_ok=True)
        so, side = d / f"libfpenv-{tag}.so", d / f"libfpenv-{tag}.sha256"
        if not (so.exists() and side.exists() and side.read_text().strip() == hashlib.sha256(so.read_bytes()).hexdigest()):
            with tempfile.TemporaryDirectory(dir=d) as td:
                (Path(td) / "f.c").write_text(_SRC)
                t = Path(td) / "l.so"
                subprocess.run(["cc", "-O1", "-shared", "-fPIC", str(Path(td) / "f.c"), "-o", str(t), "-lm"], check=True)
                (Path(td) / "s").write_text(hashlib.sha256(t.read_bytes()).hexdigest())
                os.replace(t, so)
                os.replace(Path(td) / "s", side)
        L = ctypes.CDLL(str(so))
        L.fp_set_mxcsr_bits.argtypes = [ctypes.c_uint, ctypes.c_uint]
        _lib = L
    return _lib


def check() -> tuple[bool, str]:
    """(ok, reason) for the calling thread."""
    L = lib()
    bad = []
    if L.fp_round():
        bad.append("ROUNDING_NOT_TO_NEAREST")
    f = L.fp_flush()
    if platform.machine() == "x86_64":
        if f & 1:
            bad.append("FTZ_SET")
        if f & 2:
            bad.append("DAZ_SET")
    elif f:
        bad.append("FLUSH_TO_ZERO_SET")
    return (not bad), ",".join(bad) or "OK"
