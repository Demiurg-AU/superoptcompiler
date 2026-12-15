"""C-16: exhaustive characterizations against the rigorous exp enclosure (verifier/rigorous_exp.c).
No library-accuracy assumption: rho = max over every binary32 input of max(|v - lo|, |hi - v|)/lo, upward.

  expf_rel_rig            glibc expf, every binary32 t in [-4, 0]
  expf_rel_wide_rig       glibc expf, every binary32 t in [-64, 0] and [0, 64]
  np_expf32_rel_wide_rig  numpy float32 exp, same inputs (SIMD dispatch recorded)
Usage: python3 -m runtime.numeric_characterization.run_rigorous"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from runtime.numeric_characterization import DATA, conditions_key, machine_conditions
from verifier import rigorous_exp as R

TOOL = {"rigorous_exp_c_sha256": hashlib.sha256(R.SRC.read_bytes()).hexdigest(), "flags": R.FLAGS,
        "reference": "interval enclosure: IEEE round-to-nearest + outward widening per operation, Cody-Waite ln2, Taylor 20 + remainder"}


def _write(kind: str, rec: dict) -> None:
    rec.update(kind=kind, conditions=machine_conditions(), tool=TOOL)
    (DATA / f"{kind}-{conditions_key()}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")


def glibc(lo_hi) -> dict:
    parts = [R.expf_exhaustive(lo, hi) for lo, hi in lo_hi]
    return {"parts": parts, "inputs": sum(p["inputs"] for p in parts),
            "max_rel_error": max(p["max_rel_error"] for p in parts), "domain": [lo_hi[0][0], lo_hi[-1][1]]}


def numpy_f32_part(sign: int, limit: float = 64.0, chunk: int = 1 << 24) -> dict:
    """One sign half of the numpy enumeration (deterministic range; parts merged by max and sum)."""
    hi_bits = int(np.array(limit, np.float32).view(np.uint32))
    w, at, n = 0.0, None, 0
    for start in range(0, hi_bits + 1, chunk):
        bits = np.arange(start, min(start + chunk, hi_bits + 1), dtype=np.uint64).astype(np.uint32) | np.uint32(sign)
        t = bits.view(np.float32)
        r, i = R.check_f32(t, np.exp(t))
        if r > w:
            w, at = r, float(t[i])
        n += t.size
    return {"sign": sign, "inputs": n, "max_rel_error": w, "at": at}


def numpy_f32_parallel(limit: float = 64.0) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    from runtime.numeric_characterization.run_wide import numpy_simd
    with ProcessPoolExecutor(2) as ex:
        parts = list(ex.map(numpy_f32_part, (0, 0x80000000)))
    best = max(parts, key=lambda p: p["max_rel_error"])
    return {"parts": parts, "inputs": sum(p["inputs"] for p in parts), "max_rel_error": best["max_rel_error"],
            "at": best["at"], "domain": [-limit, limit], "numpy_simd": numpy_simd()}


def numpy_f32(limit: float = 64.0, chunk: int = 1 << 24) -> dict:
    from runtime.numeric_characterization.run_wide import numpy_simd
    hi_bits = int(np.array(limit, np.float32).view(np.uint32))
    w, at, n = 0.0, None, 0
    for sign in (0, 0x80000000):
        for start in range(0, hi_bits + 1, chunk):
            bits = np.arange(start, min(start + chunk, hi_bits + 1), dtype=np.uint64).astype(np.uint32) | np.uint32(sign)
            t = bits.view(np.float32)
            r, i = R.check_f32(t, np.exp(t))
            if r > w:
                w, at = r, float(t[i])
            n += t.size
    return {"inputs": n, "max_rel_error": w, "at": at, "domain": [-limit, limit], "numpy_simd": numpy_simd()}


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["numpy"]:
        t0 = time.time()
        _write("np_expf32_rel_wide_rig", numpy_f32_parallel() | {"seconds": round(time.time() - t0, 1)})
        raise SystemExit(0)
    t0 = time.time()
    _write("expf_rel_rig", glibc([(-4.0, 0.0)]) | {"seconds": round(time.time() - t0, 1)})
    t0 = time.time()
    _write("expf_rel_wide_rig", glibc([(-64.0, 0.0), (0.0, 64.0)]) | {"seconds": round(time.time() - t0, 1)})
    t0 = time.time()
    _write("np_expf32_rel_wide_rig", numpy_f32() | {"seconds": round(time.time() - t0, 1)})
    for k in ("expf_rel_rig", "expf_rel_wide_rig", "np_expf32_rel_wide_rig"):
        d = json.loads((DATA / f"{k}-{conditions_key()}.json").read_text())
        print(k, d["inputs"], d["max_rel_error"], d.get("seconds"))
