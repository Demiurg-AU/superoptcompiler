"""C-19: independent reference for narrow number formats (BF16, FP16, FP8 E4M3FN/E5M2, E2M1, E8M0, INT8, INT4).

Written from the format parameters only, in exact rational arithmetic (fractions.Fraction); it does not call the
production converters in frontend/ and uses no numpy in the arithmetic. It is the yardstick the production code is
tested against, together with a second, third-party reference (ml_dtypes) in the tests.

Rounding is round-to-nearest, ties to the even code, for every narrowing conversion. Overflow is explicit:
'saturate' clamps to the largest finite value, 'ieee' rounds to Inf where the format has one (IEEE rule: |x| at or
beyond max + half an ulp of max), 'refuse' raises. Non-finite inputs to a quantizer raise NONFINITE_INPUT.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as Fr
from functools import lru_cache

NAN = "nan"


@dataclass(frozen=True)
class MiniFloat:
    name: str
    ebits: int
    mbits: int
    bias: int
    has_inf: bool          # exponent all-ones, mantissa 0 -> Inf; other all-ones patterns NaN (IEEE-like)
    fn_nan: bool           # 'fn' encoding: only S.1..1.1..1 is NaN, the rest of the top binade is finite

    @property
    def bits(self) -> int:
        return 1 + self.ebits + self.mbits


FORMATS = {
    "bf16": MiniFloat("bf16", 8, 7, 127, True, False),
    "fp16": MiniFloat("fp16", 5, 10, 15, True, False),
    "e4m3fn": MiniFloat("e4m3fn", 4, 3, 7, False, True),
    "e5m2": MiniFloat("e5m2", 5, 2, 15, True, False),
    "e2m1": MiniFloat("e2m1", 2, 1, 1, False, False),   # no Inf, no NaN
}
INT_RANGE = {"int8": (-127, 127), "int4": (-7, 7)}      # symmetric quantization ranges (contract)
MX_BLOCK = 32


def decode(fmt: str, code: int):
    """Exact value of a code: Fraction, '+inf'/'-inf', or 'nan'. -0 is returned as Fraction(0) with sign lost;
    use is_negative_zero for the sign."""
    if fmt == "e8m0":
        return NAN if code == 0xFF else Fr(2) ** (code - 127)
    f = FORMATS[fmt]
    sign = -1 if code >> (f.ebits + f.mbits) & 1 else 1
    e = (code >> f.mbits) & ((1 << f.ebits) - 1)
    m = code & ((1 << f.mbits) - 1)
    top = (1 << f.ebits) - 1
    if f.has_inf and e == top:
        return NAN if m else ("+inf" if sign > 0 else "-inf")
    if f.fn_nan and e == top and m == (1 << f.mbits) - 1:
        return NAN
    if e == 0:
        v = Fr(m, 1 << f.mbits) * Fr(2) ** (1 - f.bias)
    else:
        v = (1 + Fr(m, 1 << f.mbits)) * Fr(2) ** (e - f.bias)
    return sign * v


@lru_cache(maxsize=None)
def _positive_table(fmt: str) -> tuple[tuple[Fr, ...], tuple[int, ...]]:
    """Finite non-negative values in increasing order with their codes (sign bit clear)."""
    f = FORMATS[fmt]
    vals, codes = [], []
    for c in range(1 << (f.ebits + f.mbits)):
        v = decode(fmt, c)
        if isinstance(v, Fr):
            vals.append(v)
            codes.append(c)
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    vals = [vals[i] for i in order]
    codes = [codes[i] for i in order]
    assert all(a < b for a, b in zip(vals, vals[1:])), fmt
    return tuple(vals), tuple(codes)


def max_finite(fmt: str) -> Fr:
    return _positive_table(fmt)[0][-1]


def _inf_code(fmt: str, negative: bool) -> int:
    f = FORMATS[fmt]
    c = ((1 << f.ebits) - 1) << f.mbits
    return c | (1 << (f.bits - 1)) if negative else c


def encode(fmt: str, x, overflow: str = "saturate") -> int:
    """RNE encoding of a finite rational/float x. Non-finite x raises NONFINITE_INPUT."""
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError("NONFINITE_INPUT")
    f = FORMATS[fmt]
    sbit = 1 << (f.bits - 1)
    neg = (x < 0) or (isinstance(x, float) and x == 0 and math.copysign(1.0, x) < 0)
    ax = abs(Fr(x))
    vals, codes = _positive_table(fmt)
    top = vals[-1]
    if ax > top:
        if overflow == "refuse":
            raise ValueError("OVERFLOW")
        if overflow == "ieee" and f.has_inf:
            # the next binade's first value 2^(emax+1) acts as an even neighbour of max (all-ones mantissa)
            nxt = Fr(2) ** (((1 << f.ebits) - 2) - f.bias + 1)
            mid = (top + nxt) / 2
            if ax >= mid:
                return _inf_code(fmt, neg)
            return codes[-1] | (sbit if neg else 0)
        return codes[-1] | (sbit if neg else 0)
    i = bisect_left(vals, ax)
    if vals[i] == ax:
        c = codes[i]
    else:
        lo, hi = vals[i - 1], vals[i]
        mid = (lo + hi) / 2
        if ax < mid:
            c = codes[i - 1]
        elif ax > mid:
            c = codes[i]
        else:
            c = codes[i - 1] if codes[i - 1] % 2 == 0 else codes[i]
    return c | (sbit if neg else 0)


def round_half_even(q: Fr) -> int:
    fl = math.floor(q)
    d = q - fl
    if d < Fr(1, 2):
        return fl
    if d > Fr(1, 2):
        return fl + 1
    return fl if fl % 2 == 0 else fl + 1


def quantize_int(values, kind: str):
    """Symmetric integer quantization: scale = amax / qmax (exact), q = clamp(RNE(x / scale))."""
    lo, hi = INT_RANGE[kind]
    xs = [Fr(v) for v in _finite(values)]
    amax = max((abs(v) for v in xs), default=Fr(0))
    scale = amax / hi if amax else Fr(1)
    return [min(hi, max(lo, round_half_even(v / scale))) for v in xs], scale


def _finite(values):
    for v in values:
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("NONFINITE_INPUT")
    return values


def quantize_per_tensor(values, fmt: str):
    """Existing ABI semantics, exact: scale = amax / max_finite, codes = RNE(x / scale) saturating."""
    xs = [Fr(v) for v in _finite(values)]
    amax = max((abs(v) for v in xs), default=Fr(0))
    scale = amax / max_finite(fmt) if amax else Fr(1)
    return [encode(fmt, v / scale) for v in xs], scale


def _emax(fmt: str) -> int:
    """Exponent of the largest finite value: floor(log2(max_finite))."""
    m = max_finite(fmt)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    while Fr(2) ** e > m:
        e -= 1
    while Fr(2) ** (e + 1) <= m:
        e += 1
    return e


def floor_log2(v: Fr) -> int:
    e = v.numerator.bit_length() - v.denominator.bit_length()
    while Fr(2) ** e > v:
        e -= 1
    while Fr(2) ** (e + 1) <= v:
        e += 1
    return e


def mx_quantize(values, elem: str = "e2m1", block: int = MX_BLOCK):
    """OCP MX conversion (v1.0 section 6.3 semantics): per block of `block` elements, shared exponent
    X = floor(log2(amax)) - emax_elem, scale code E8M0 = X + 127, elements = RNE(v / 2^X), saturating.
    A block of zeros gets X = -127 (smallest scale). Returns [(e8m0_code, [codes...]), ...]."""
    xs = [Fr(v) for v in _finite(values)]
    out = []
    for b in range(0, len(xs), block):
        blk = xs[b:b + block]
        amax = max(abs(v) for v in blk)
        x = (floor_log2(amax) - _emax(elem)) if amax else -127
        x = max(-127, min(127, x))
        s = Fr(2) ** x
        out.append((x + 127, [encode(elem, v / s) for v in blk]))
    return out


def mx_dequantize(blocks, elem: str = "e2m1"):
    res = []
    for sc, codes in blocks:
        s = decode("e8m0", sc)
        res.extend(decode(elem, c) * s for c in codes)
    return res


def gamma(n: int, u: Fr = Fr(1, 2 ** 24)) -> Fr:
    """Higham gamma_n = n u / (1 - n u) for fp32 (u = 2^-24)."""
    return n * u / (1 - n * u)


def dot_error_bound(a, b) -> Fr:
    """|fl(sum a_i b_i) - sum a_i b_i| <= gamma_{n} sum |a_i b_i| when every product is exact in fp32 and the
    sum is accumulated left to right in fp32 (recursive summation, any order: gamma_{n-1} suffices; gamma_n kept)."""
    return gamma(len(a)) * sum(abs(Fr(x) * Fr(y)) for x, y in zip(a, b))


def product_exact_in_fp32(fmt: str) -> bool:
    """A product of two values of the format fits in fp32's 24-bit significand and exponent range."""
    f = FORMATS[fmt]
    p = f.mbits + 1
    lo = 1 - f.bias - f.mbits                     # smallest subnormal exponent
    hi = _emax(fmt)
    return 2 * p <= 24 and 2 * lo >= -149 and 2 * hi + 1 <= 127


def gemm_bound_check(Av, Bv, C0, out, alpha, beta, K) -> dict:
    """C-27: out (M x N floats from an fp32 kernel computing alpha*A@B + beta*C0 with separate roundings) against
    the exact value from the DECODED operands Av, Bv (Fractions). Every narrow product is exact in fp32, so
    |out - exact| <= gamma_{K+1} (|alpha| sum|a b| + |beta c0|) (Higham; recursive summation in any order)."""
    M, N = len(C0), len(C0[0])
    worst_ratio, worst_err = Fr(0), Fr(0)
    for i in range(M):
        for j in range(N):
            c0 = Fr(float(C0[i][j]))
            S = sum(Av[i][k] * Bv[k][j] for k in range(K))
            A1 = sum(abs(Av[i][k] * Bv[k][j]) for k in range(K))
            exact = Fr(alpha) * S + Fr(beta) * c0
            bound = gamma(K + 1) * (abs(Fr(alpha)) * A1 + abs(Fr(beta) * c0))
            o = float(out[i][j])
            if not math.isfinite(o):
                return {"status": "FAIL", "reason": f"non-finite output at {i},{j}"}
            err = abs(Fr(o) - exact)
            if err > bound:
                return {"status": "FAIL", "reason": f"bound violated at {i},{j}", "err": float(err), "bound": float(bound)}
            if bound:
                worst_ratio = max(worst_ratio, err / bound)
            worst_err = max(worst_err, err)
    return {"status": "PASS", "max_abs_err": float(worst_err), "max_err_over_bound": float(worst_ratio)}
