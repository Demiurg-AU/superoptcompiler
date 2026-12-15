"""C-03: machine characterizations that numerical certificates may rely on.

A characterization is computed by complete enumeration (every binary32 input of a stated domain) or by an exact
constant measurement, and is valid only for the conditions it records (glibc, libm.so.6 sha256, CPU FMA flag ->
glibc expf IFUNC variant, numpy version, kernel profile). derive_abs_bound uses a characterization only when
the running machine matches; otherwise no PROVEN claim is made."""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def _loaded_libm() -> str | None:
    ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            p = line.split()[-1]
            if "/libm.so" in p or p.endswith("/libm.so.6"):
                return os.path.realpath(p)
    except OSError:
        pass
    return None


@lru_cache(maxsize=1)
def machine_conditions() -> dict:
    import numpy
    libm = _loaded_libm()
    flags = set()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
    except OSError:
        pass
    return {"glibc": os.confstr("CS_GNU_LIBC_VERSION") if hasattr(os, "confstr") else None,
            "libm_path": libm,
            "libm_sha256": hashlib.sha256(Path(libm).read_bytes()).hexdigest() if libm else None,
            "cpu_fma": "fma" in flags, "numpy": numpy.__version__}


def conditions_key(c: dict | None = None) -> str:
    c = c or machine_conditions()
    keep = {k: c[k] for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def load(kind: str, **match) -> dict | None:
    """The characterization of `kind` valid on THIS machine (and matching extra fields), or None."""
    prof = match.get("profile")
    f = DATA / (f"{kind}-{prof}-{conditions_key()}.json" if prof else f"{kind}-{conditions_key()}.json")
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    cur = machine_conditions()
    if any(d["conditions"].get(k) != cur.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")):
        return None
    for k, v in match.items():
        if d.get(k) != v:
            return None
    return d
