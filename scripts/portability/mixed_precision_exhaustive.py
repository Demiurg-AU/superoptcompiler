"""C-19: all 2^32 float32 bit patterns through the production narrowing converters, against ml_dtypes.

    python3 scripts/portability/mixed_precision_exhaustive.py OUT.json [WORKERS]

bf16: frontend.bf16_avx512.float32_to_bf16_u16 vs ml_dtypes.bfloat16 — equal bits for every non-NaN input; for NaN
inputs both must be NaN and keep the sign.
e4m3fn / e5m2 / e2m1: frontend.fp8_avx512.rne_codes_from_lut (the rounding core of the fp8 and mxfp4 quantizers,
scale 1) vs ml_dtypes casts — equal codes for every finite input with |x| <= max finite; above it the production
code must be the saturated max with the input's sign (ml_dtypes' own overflow policy is not adopted). NaN/Inf
inputs are not given to the quantizer core (the quantizers refuse them; tested separately).
Chunks of 2^24 patterns, deterministic order, results merged by summation; every chunk is counted.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CHUNK = 1 << 24
FMTS = ("e4m3fn", "e5m2", "e2m1")


def _luts():
    from frontend.fp8_avx512 import build_fp8_lut_f32
    from frontend.hadamard_mxfp4_avx512 import MXFP4_E2M1_LUT
    return {"e4m3fn": (build_fp8_lut_f32("e4m3"), 0x80, 448.0), "e5m2": (build_fp8_lut_f32("e5m2"), 0x80, 57344.0),
            "e2m1": (MXFP4_E2M1_LUT, 0x8, 6.0)}


def chunk(k: int) -> dict:
    import ml_dtypes
    from frontend.bf16_avx512 import float32_to_bf16_u16
    from frontend.fp8_avx512 import rne_codes_from_lut
    u = np.arange(k * CHUNK, (k + 1) * CHUNK, dtype=np.uint64).astype(np.uint32)
    x = u.view(np.float32)
    res = {"chunk": k, "n": int(u.size)}
    nan = np.isnan(x)
    prod = float32_to_bf16_u16(x)
    ref = x.astype(ml_dtypes.bfloat16).view(np.uint16)
    ok = (prod == ref) | (nan & ((prod & 0x7FFF) > 0x7F80) & ((prod >> 15) == (u >> 31)))
    res["bf16"] = {"checked": int(u.size), "mismatch": int((~ok).sum()),
                   "first": (hex(int(u[~ok][0])) if (~ok).any() else None)}
    fin = np.isfinite(x)
    luts = _luts()
    mlt = {"e4m3fn": ml_dtypes.float8_e4m3fn, "e5m2": ml_dtypes.float8_e5m2, "e2m1": ml_dtypes.float4_e2m1fn}
    for f in FMTS:
        lut, sb, mx = luts[f]
        xf = x[fin]
        c = rne_codes_from_lut(xf, lut, sb)
        inr = np.abs(xf) <= np.float32(mx)
        r = xf[inr].astype(mlt[f]).view(np.uint8)
        if f == "e2m1":
            r = r & 0x0F
        bad_in = int((c[inr] != r).sum())
        top = c[~inr] & (sb - 1)
        maxc = int(np.max(np.where(np.diff(lut[:sb].astype(np.float64)) > 0)[0]) + 1)
        sgn = (c[~inr] & sb) != 0
        bad_out = int(((top != maxc) | (sgn != np.signbit(xf[~inr]))).sum())
        res[f] = {"in_range": int(inr.sum()), "mismatch_in_range": bad_in, "saturated": int((~inr).sum()),
                  "mismatch_saturation": bad_out}
    return res


def main(out: Path, workers: int) -> dict:
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(chunk, range(1 << 8)))
    assert sorted(r["chunk"] for r in rows) == list(range(256))
    tot = {"patterns": sum(r["n"] for r in rows),
           "bf16_mismatch": sum(r["bf16"]["mismatch"] for r in rows)}
    for f in FMTS:
        tot[f] = {k: sum(r[f][k] for r in rows) for k in ("in_range", "mismatch_in_range", "saturated",
                                                           "mismatch_saturation")}
    import ml_dtypes
    rep = {"what": __doc__.strip().splitlines()[0], "ml_dtypes": ml_dtypes.__version__, "numpy": np.__version__,
           "chunks": len(rows), "seconds": round(time.time() - t, 1), "totals": tot,
           "first_bf16_mismatch": next((r["bf16"]["first"] for r in rows if r["bf16"]["first"]), None)}
    out.write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2)["totals"]))
