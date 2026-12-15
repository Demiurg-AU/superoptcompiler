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


def _read_valid(f: Path) -> dict | None:
    """Parsed characterization, or None when unreadable, not an object, without conditions, or with a measured
    maximum that is not a finite non-negative number."""
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not isinstance(d.get("conditions"), dict):
        return None
    for k, v in d.items():
        if k.startswith("max_") and (isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 <= v < float("inf"))):
            return None
    return d


def load(kind: str, **match) -> dict | None:
    """The characterization of `kind` valid on THIS machine (and matching extra fields), or None."""
    prof = match.get("profile")
    f = DATA / (f"{kind}-{prof}-{conditions_key()}.json" if prof else f"{kind}-{conditions_key()}.json")
    if not f.exists():
        return None
    d = _read_valid(f)                       # ENV-RECHAR-01: a damaged file is refused, never half-used
    if d is None:
        return None
    from runtime.numeric_characterization import provenance   # C-23: measured HERE, by THIS program
    if not provenance.check(f, d)[0]:
        return None
    cur = machine_conditions()
    if any(d["conditions"].get(k) != cur.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")):
        return None
    for k, v in match.items():
        if d.get(k) != v:
            return None
    return d


# ---- C-08: TARGET characterizations (cross sysroot + qemu-user or a native target) ----

def _ld_script_members(p: Path) -> list[Path]:
    """libm.a may be a GNU ld script (GROUP(...)); hash the archives it names, in order."""
    head = p.read_bytes()[:4096]
    if not head.startswith(b"/* GNU ld script") and b"GROUP" not in head[:512]:
        return [p]
    import re as _re
    txt = p.read_text(errors="replace")
    return [Path(x) for x in _re.findall(r"(/[^\s()]+\.a)", txt)] or [p]


def target_conditions(triple: str) -> dict | None:
    """Conditions a target characterization is valid for; None if the cross toolchain/sysroot is absent."""
    import shutil
    import subprocess
    gcc = shutil.which(f"{triple}-gcc")
    libm = Path(f"/usr/{triple}/lib/libm.a")
    if not gcc or not libm.exists():
        return None
    h = hashlib.sha256()
    members = _ld_script_members(libm)
    for m in members:
        h.update(m.read_bytes())
    ver = subprocess.run([gcc, "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    qemu = shutil.which(f"qemu-{triple.split('-')[0]}")
    qv = subprocess.run([qemu, "--version"], capture_output=True, text=True).stdout.splitlines()[:1] if qemu else []
    return {"triple": triple, "libm_a_sha256": h.hexdigest(), "libm_a_members": [m.name for m in members],
            "cross_gcc": ver[0] if ver else None, "qemu": qv[0] if qv else None}


def target_key(c: dict) -> str:
    keep = {k: c[k] for k in ("triple", "libm_a_sha256", "cross_gcc", "qemu")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def load_target(kind: str, triple: str) -> dict | None:
    """The TARGET characterization of `kind` for `triple`, valid only for the current cross sysroot + qemu."""
    cur = target_conditions(triple)
    if cur is None:
        return None
    f = DATA / f"{kind}-target-{triple}-{target_key(cur)}.json"
    if not f.exists():
        return None
    d = _read_valid(f)
    if d is None:
        return None
    from runtime.numeric_characterization import provenance   # C-23
    if not provenance.check(f, d)[0]:
        return None
    if any(d["conditions"].get(k) != cur.get(k) for k in ("triple", "libm_a_sha256", "cross_gcc", "qemu")):
        return None
    return d
