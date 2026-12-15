"""C-12: exhaustive characterizations on [-64, 64] for the composite block bound.

  expf_rel_wide       glibc expf (this machine) vs expl, every binary32 t in [-64, 0] and [0, 64] (expf_rel.c)
  np_expf32_rel_wide  numpy float32 exp (the scalar_reference of silu/swiglu) vs float64 exp, same inputs;
                      rho = w (1 + 2^-50) + A-expl (numpy float64 exp rel error <= 2^-40, conservative)

Both are valid only for the recorded machine conditions; the numpy one also for the recorded SIMD dispatch.
Usage: python3 -m runtime.numeric_characterization.run_wide"""
from __future__ import annotations

import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from runtime.numeric_characterization import DATA, conditions_key, machine_conditions

HERE = Path(__file__).resolve().parent
A_EXPL = Fraction(1, 2 ** 40)


def numpy_simd() -> dict:
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    keep = ("FMA3", "AVX2", "AVX512F", "AVX512_SKX", "AVX512_ICL", "AVX512_SPR", "ASIMD", "SVE")
    return {"features": {k: bool(__cpu_features__.get(k)) for k in keep}, "dispatch": list(__cpu_dispatch__)}


def glibc_wide(work: Path) -> dict:
    exe = work / "expf_rel"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", str(HERE / "expf_rel.c"), "-o", str(exe), "-lm"], check=True)
    parts = [json.loads(subprocess.run([str(exe), lo, hi], capture_output=True, text=True, check=True).stdout)
             for lo, hi in (("-64", "0"), ("0", "64"))]
    w = max(p["max_rel_error"] for p in parts)
    return {"kind": "expf_rel_wide", "domain": [-64.0, 64.0], "inputs": sum(p["inputs"] for p in parts),
            "parts": parts, "max_rel_error": w, "reference": "expl (x87 80-bit)", "conditions": machine_conditions()}


def numpy_wide(chunk: int = 1 << 24) -> dict:
    hi_bits = int(np.array(64.0, np.float32).view(np.uint32))
    w, n, at = 0.0, 0, None
    for sign in (0, 0x80000000):
        for start in range(0, hi_bits + 1, chunk):
            bits = np.arange(start, min(start + chunk, hi_bits + 1), dtype=np.uint64).astype(np.uint32) | np.uint32(sign)
            t = bits.view(np.float32)
            e = np.exp(t)                                        # numpy float32 exp: the reference under test
            E = np.exp(t.astype(np.float64))
            rel = np.abs(e.astype(np.float64) - E) / E
            i = int(np.argmax(rel))
            if rel[i] > w:
                w, at = float(rel[i]), float(t[i])
            n += t.size
    rho = Fraction(repr(w)) * (1 + Fraction(1, 2 ** 50)) + A_EXPL
    return {"kind": "np_expf32_rel_wide", "domain": [-64.0, 64.0], "inputs": n, "max_rel_vs_float64_exp": w, "at": at,
            "max_rel_error": float(rho) * (1 + 1e-15), "derivation": "w(1+2^-50) + A-expl (numpy float64 exp <= 2^-40)",
            "numpy_simd": numpy_simd(), "conditions": machine_conditions()}


def main():
    with tempfile.TemporaryDirectory(prefix="superopt-wide-") as td:
        g = glibc_wide(Path(td))
    (DATA / f"expf_rel_wide-{conditions_key()}.json").write_text(json.dumps(g, indent=1) + "\n")
    m = numpy_wide()
    (DATA / f"np_expf32_rel_wide-{conditions_key()}.json").write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({"glibc": g["max_rel_error"], "numpy": m["max_rel_error"], "inputs": [g["inputs"], m["inputs"]]}))


if __name__ == "__main__":
    main()
