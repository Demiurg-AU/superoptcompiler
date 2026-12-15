"""C-19: mixed precision — production converters against two independent references:
runtime.mixed_precision (exact rationals, written from the format parameters) and ml_dtypes (third party)."""
import json
import math
import random
from fractions import Fraction as Fr
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from frontend.fp8_avx512 import build_fp8_lut_f32, quantize_f32_to_fp8_u8, rne_codes_from_lut
from frontend.hadamard_mxfp4_avx512 import MXFP4_E2M1_LUT, quantize_pack_mxfp4_u8, unpack_mxfp4_u8_to_f32
from frontend.vnni_int8_avx512 import MAX_SAFE_INT8_K
from runtime import mixed_precision as mp

ROOT = Path(__file__).resolve().parents[1]
EXH = ROOT / "evidence/portability/CLOUD2/C-19/exhaustive-f32.json"
ML = {"e4m3fn": ml_dtypes.float8_e4m3fn, "e5m2": ml_dtypes.float8_e5m2, "e2m1": ml_dtypes.float4_e2m1fn,
      "bf16": ml_dtypes.bfloat16, "fp16": np.float16}
PROD = {"e4m3fn": (build_fp8_lut_f32("e4m3"), 0x80), "e5m2": (build_fp8_lut_f32("e5m2"), 0x80),
        "e2m1": (MXFP4_E2M1_LUT, 0x8)}


def _ml_decode(fmt, code):
    dt = ML[fmt]
    if fmt == "e2m1":
        return float(np.array([code], np.uint8).view(dt)[0])
    width = np.uint16 if fmt in ("bf16", "fp16") else np.uint8
    return float(np.array([code], width).view(dt)[0])


def _same(ref, val: float) -> bool:
    if ref == mp.NAN:
        return math.isnan(val)
    if ref in ("+inf", "-inf"):
        return val == (math.inf if ref == "+inf" else -math.inf)
    return Fr(val) == ref


# ---- decode: every code, three-way ----

@pytest.mark.parametrize("fmt", ["e4m3fn", "e5m2", "e2m1", "bf16", "fp16"])
def test_every_code_decodes_identically_in_both_references(fmt):
    for c in range(1 << mp.FORMATS[fmt].bits):
        assert _same(mp.decode(fmt, c), _ml_decode(fmt, c)), (fmt, hex(c))


@pytest.mark.parametrize("fmt", ["e4m3fn", "e5m2", "e2m1"])
def test_production_luts_match_the_reference_on_finite_codes(fmt):
    lut = PROD[fmt][0]
    for c in range(len(lut)):
        r = mp.decode(fmt, c)
        if isinstance(r, Fr):
            assert Fr(float(lut[c])) == r, (fmt, hex(c))
        else:                                    # NaN/Inf codes are sanitized to 0.0 in the production LUT
            assert lut[c] == 0.0


def test_bf16_decode_every_code():
    codes = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    prod = bf16_u16_to_float32(codes)
    ref = codes.view(ml_dtypes.bfloat16).astype(np.float32)
    assert np.array_equal(prod.view(np.uint32)[~np.isnan(ref)], ref.view(np.uint32)[~np.isnan(ref)])
    assert np.array_equal(np.isnan(prod), np.isnan(ref))


def test_e8m0_scale_decode():
    for c in range(256):
        assert _same(mp.decode("e8m0", c), _ml_decode_e8m0(c)), c


def _ml_decode_e8m0(c):
    return float(np.array([c], np.uint8).view(ml_dtypes.float8_e8m0fnu)[0])


# ---- encode: every midpoint and its float32 neighbours ----

def _edge_inputs(fmt):
    vals, _ = mp._positive_table(fmt)
    pts = set()
    for a, b in zip(vals, vals[1:]):
        for v in (a, b, (a + b) / 2):
            f = np.float32(float(v))
            if Fr(float(f)) != v:                # midpoint not representable in float32: use the two neighbours
                pts.add(float(np.nextafter(f, np.float32(0))))
            pts.add(float(f))
            pts.add(float(np.nextafter(f, np.float32(np.inf))))
            pts.add(float(np.nextafter(f, np.float32(0))))
    top = float(vals[-1])
    pts |= {top * 1.01, top * 4, 1e-40, 1e-45}
    pts = sorted(p for p in pts if p >= 0 and math.isfinite(float(np.float32(min(p, 3.4e38)))) and p < 3.4028235e38)
    return np.array(pts + [-p for p in pts], dtype=np.float32)


@pytest.mark.parametrize("fmt", ["e4m3fn", "e5m2", "e2m1"])
def test_narrowing_rounds_to_nearest_even_on_every_midpoint(fmt):
    x = _edge_inputs(fmt)
    lut, sb = PROD[fmt]
    prod = rne_codes_from_lut(x, lut, sb)
    top = float(mp.max_finite(fmt))
    ml = x.astype(ML[fmt]).view(np.uint8) & (0x0F if fmt == "e2m1" else 0xFF)
    for xi, p, m in zip(x.tolist(), prod.tolist(), ml.tolist()):
        r = mp.encode(fmt, xi, overflow="saturate")
        assert p == r, (fmt, xi, hex(p), hex(r))
        if abs(xi) <= top:
            assert m == r, (fmt, xi, hex(m), hex(r))


def test_bf16_rounds_to_nearest_even_on_every_midpoint():
    x = _edge_inputs("bf16")
    prod = float32_to_bf16_u16(x)
    ml = x.astype(ml_dtypes.bfloat16).view(np.uint16)
    assert np.array_equal(prod, ml)
    for xi, p in zip(x[::97].tolist(), prod[::97].tolist()):
        assert p == mp.encode("bf16", xi, overflow="ieee"), xi


def test_bf16_overflow_goes_to_inf_like_ieee():
    big = np.array([3.3961776e38, 3.4028235e38, -3.4028235e38], np.float32)   # above max + half ulp
    out = float32_to_bf16_u16(big)
    for xi, p in zip(big.tolist(), out.tolist()):
        assert p == mp.encode("bf16", xi, overflow="ieee")


def test_bf16_keeps_nan_as_nan_and_inf_as_inf():
    pats = np.array([0x7FFFFFFF, 0xFFFFFFFF, 0x7F800001, 0xFF800001, 0x7FC00000, 0x7F800000, 0xFF800000],
                    dtype=np.uint32)
    out = float32_to_bf16_u16(pats.view(np.float32))
    back = bf16_u16_to_float32(out)
    assert np.isnan(back[:5]).all() and (np.signbit(back[:5]) == np.array([0, 1, 0, 1, 0], bool)).all()
    assert back[5] == np.inf and back[6] == -np.inf


# ---- quantizers ----

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_quantizers_refuse_non_finite_inputs(bad):
    a = np.array([[1.0, bad]], np.float32)
    with pytest.raises(ValueError, match="NONFINITE_INPUT"):
        quantize_f32_to_fp8_u8(a, "e4m3")
    with pytest.raises(ValueError, match="NONFINITE_INPUT"):
        quantize_f32_to_fp8_u8(a, "e5m2")
    with pytest.raises(ValueError, match="NONFINITE_INPUT"):
        quantize_pack_mxfp4_u8(a)
    with pytest.raises(ValueError, match="NONFINITE_INPUT"):
        mp.quantize_per_tensor([1.0, float(bad)], "e4m3fn")


@pytest.mark.parametrize("fmt,prod_fmt", [("e4m3fn", "e4m3"), ("e5m2", "e5m2")])
def test_fp8_quantizer_matches_reference_on_its_own_scaled_values(fmt, prod_fmt):
    rng = np.random.default_rng(19)
    a = np.concatenate([rng.standard_normal(4000), rng.standard_normal(50) * 1e3, [0.0, -0.0]]).astype(np.float32)
    codes, scale = quantize_f32_to_fp8_u8(a, prod_fmt)
    scaled = a / np.float32(scale)                          # the production's own float scaling
    for xi, c in zip(scaled.tolist(), codes.tolist()):
        assert c == mp.encode(fmt, xi), (xi, hex(c))
    # scale: amax maps to the largest finite value, within one rounding of the exact scale
    assert abs(Fr(scale) - Fr(float(np.max(np.abs(a)))) / mp.max_finite(fmt)) <= Fr(scale) * Fr(1, 2 ** 52)


def test_mxfp4_quantizer_rne_and_ties():
    a = np.array([[6.0, 0.25, 0.75, 5.0, 2.5, 1.25, -0.75, -5.0]], np.float32)   # scale 1, all ties except 6.0
    packed, scale = quantize_pack_mxfp4_u8(a)
    assert scale == 1.0
    deq = unpack_mxfp4_u8_to_f32(packed)[0]
    exp = [float(mp.decode("e2m1", mp.encode("e2m1", float(v)))) for v in a[0]]
    assert deq.tolist() == exp == [6.0, 0.0, 1.0, 4.0, 2.0, 1.0, -1.0, -4.0]


# ---- MX block scaling (reference) ----

def test_mx_block_scaling_follows_the_shared_exponent_rule():
    rng = random.Random(7)
    vals = [rng.uniform(-1, 1) * 10 ** rng.randint(-6, 6) for _ in range(32 * 20)]
    blocks = mp.mx_quantize(vals, "e2m1")
    assert len(blocks) == 20
    for b, (sc, codes) in enumerate(blocks):
        blk = [Fr(v) for v in vals[32 * b:32 * b + 32]]
        amax = max(abs(v) for v in blk)
        s = mp.decode("e8m0", sc)
        assert 4 <= amax / s < 8                 # floor(log2 amax) - emax(e2m1)=2
        deq = [mp.decode("e2m1", c) * s for c in codes]
        for v, d in zip(blk, deq):
            assert abs(v - d) <= 2 * s           # <= half the largest spacing (2) in-range, or saturation 6 -> <8


def test_mx_all_zero_block_and_sizes():
    assert mp.mx_quantize([0.0] * 32)[0][0] == 0
    assert len(mp.mx_quantize([1.0] * 33)) == 2


# ---- accumulation ----

@pytest.mark.parametrize("fmt", ["e4m3fn", "e5m2", "e2m1"])
def test_narrow_products_are_exact_in_fp32(fmt):
    assert mp.product_exact_in_fp32(fmt)
    vals, _ = mp._positive_table(fmt)
    for a in vals:
        for b in vals[::max(1, len(vals) // 40)]:
            assert Fr(float(np.float32(float(a)) * np.float32(float(b)))) == a * b


def test_bf16_products_are_not_guaranteed_exact_in_fp32():
    assert not mp.product_exact_in_fp32("bf16")


@pytest.mark.parametrize("fmt", ["e4m3fn", "e5m2"])
def test_fp32_accumulation_within_gamma_bound(fmt):
    rng = np.random.default_rng(3)
    lut, _ = PROD[fmt]
    finite = np.array([float(lut[c]) for c in range(256) if isinstance(mp.decode(fmt, c), Fr)], np.float32)
    seen_error = False
    for n in (16, 256, 4096):
        a = rng.choice(finite, n)
        b = rng.choice(finite, n)
        acc = np.float32(0)
        for x, y in zip(a, b):
            acc = np.float32(acc + np.float32(x * y))
        exact = sum(Fr(float(x)) * Fr(float(y)) for x, y in zip(a, b))
        err = abs(Fr(float(acc)) - exact)
        assert err <= mp.dot_error_bound(a.tolist(), b.tolist())
        seen_error |= err > 0
    assert seen_error                            # the bound is exercised, not vacuous


def test_int8_int32_accumulation_limit_is_exact():
    worst = 128 * 128
    assert MAX_SAFE_INT8_K * worst <= 2 ** 31 - 1 < (MAX_SAFE_INT8_K + 1) * worst


def test_int_quantization_reference():
    q, s = mp.quantize_int([1.0, -1.0, 0.5, 0.25], "int8")
    assert s == Fr(1, 127) and q == [127, -127, 64, 32]          # 63.5 -> 64, 31.75 -> 32
    q4, s4 = mp.quantize_int([7.0, 3.5, 2.5, -0.5], "int4")
    assert s4 == 1 and q4 == [7, 4, 2, 0]                         # ties to even: 3.5->4, 2.5->2, -0.5->0
    assert np.array([-7, 7], np.int8).astype(ml_dtypes.int4).astype(np.int8).tolist() == [-7, 7]


# ---- outliers ----

def test_outlier_per_tensor_vs_mx_each_within_its_own_bound():
    vals = [0.01 * (i % 7 - 3) for i in range(63)] + [1000.0]
    codes, scale = mp.quantize_per_tensor(vals, "e2m1")
    pt = [mp.decode("e2m1", c) * scale for c in codes]
    pt_err = max(abs(Fr(v) - d) for v, d in zip(vals, pt))
    assert pt_err <= scale                       # in range: half the largest spacing (2) times the scale
    blocks = mp.mx_quantize(vals, "e2m1")
    mx = mp.mx_dequantize(blocks, "e2m1")
    for b, (sc, _) in enumerate(blocks):
        s = mp.decode("e8m0", sc)
        assert max(abs(Fr(v) - d) for v, d in zip(vals[32 * b:32 * b + 32], mx[32 * b:32 * b + 32])) <= 2 * s
    small_pt = sum(1 for v, d in zip(vals[:32], pt[:32]) if v != 0 and d == 0)
    small_mx = sum(1 for v, d in zip(vals[:32], mx[:32]) if v != 0 and d == 0)
    nonzero = sum(1 for v in vals[:32] if v != 0)
    assert small_pt == nonzero and small_mx == 0   # per-tensor flushes every non-zero value of the outlier-free block


# ---- exhaustive evidence ----

def test_exhaustive_float32_evidence():
    rep = json.loads(EXH.read_text())
    t = rep["totals"]
    assert t["patterns"] == 2 ** 32 and rep["chunks"] == 256
    assert t["bf16_mismatch"] == 0
    for f in ("e4m3fn", "e5m2", "e2m1"):
        assert t[f]["mismatch_in_range"] == 0 and t[f]["mismatch_saturation"] == 0
        assert t[f]["in_range"] + t[f]["saturated"] == 2 ** 32 - 2 ** 24  # finite float32 patterns
