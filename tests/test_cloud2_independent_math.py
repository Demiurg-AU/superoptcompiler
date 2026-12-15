"""C-16: independent re-verification of the bounds and characterizations (separate code paths:
mpmath 50-digit / interval arithmetic, bit-pattern recounts, a rigorous exp enclosure)."""
import json
import math
import random
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
import pytest

from runtime import numeric_bounds as nb
from runtime import numeric_characterization as ch
from runtime.hw.contracts import Contract
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec, derive_abs_bound, reference_execute
from verifier import rigorous_exp as R

mp.mp.dps = 50


def _up(x):
    """Upper end of an mpmath interval as a plain mpf (ivmpf.b is itself an interval)."""
    return mp.make_mpf(x._mpi_[1]) if hasattr(x, "_mpi_") else mp.mpf(x)
U, U64 = mp.mpf(2) ** -24, mp.mpf(2) ** -53
P32 = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")


# ---- the rigorous exp enclosure itself ----

def test_ln2_brackets_are_correct():
    import ctypes
    a, b, h = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    R.lib().rig_ln2(ctypes.byref(a), ctypes.byref(b))
    assert mp.mpf(a.value) < mp.log(2) < mp.mpf(b.value)
    R.lib().rig_ln2_split(ctypes.byref(h), ctypes.byref(a), ctypes.byref(b))
    assert mp.mpf(a.value) <= mp.log(2) - mp.mpf(h.value) <= mp.mpf(b.value)
    assert (Fr(h.value) * 1024).denominator.bit_length() <= 53 - 11      # k * LN2_HI exact for |k| < 2^11


def test_enclosure_contains_exp_and_is_narrow():
    rnd = random.Random(16)
    pts = [rnd.uniform(-700, 700) for _ in range(3000)] + [rnd.uniform(-64, 64) for _ in range(3000)] + \
          [0.0, -0.0, 5e-324, -5e-324, 1e-300, 700.0, -700.0, 64.0, -64.0, -4.0, math.log(2), float(np.float32(-0.6930855))]
    for t in pts:
        lo, hi = R.enclose(t)
        e = mp.exp(mp.mpf(t))
        assert mp.mpf(lo) <= e <= mp.mpf(hi), t
        if abs(t) <= 64:
            assert (mp.mpf(hi) - mp.mpf(lo)) / e <= 2 * nb.ENC_REF, t
    with pytest.raises(ValueError):
        R.enclose(800.0)
    with pytest.raises(ValueError):
        R.enclose(float("nan"))


def test_reference_exp_refuses_a_wide_enclosure(monkeypatch):
    monkeypatch.setattr(R, "REF_HALFWIDTH_MAX", 1e-30)
    with pytest.raises(ArithmeticError, match="TOO_WIDE"):
        R.exp_reference(np.array([-1.0]))


# ---- characterizations: completeness of the enumeration, consistency of the references ----

def _count(lo: float, hi: float) -> int:
    """Number of binary32 values t with lo <= t <= hi, from bit patterns (both zeros counted)."""
    b = lambda x: int(np.array(abs(x), np.float32).view(np.uint32))
    if lo >= 0:
        return b(hi) - b(lo) + 1 + (1 if lo == 0 else 0)
    if hi <= 0:
        return b(lo) - b(hi) + 1 + (1 if hi == 0 else 0)
    return b(lo) + 1 + b(hi) + 1


@pytest.mark.parametrize("kind,parts", [("expf_rel_rig", [(-4.0, 0.0)]), ("expf_rel_wide_rig", [(-64.0, 0.0), (0.0, 64.0)]),
                                        ("expf_rel", [(-4.0, 0.0)])])
def test_enumeration_covers_every_binary32(kind, parts):
    d = ch.load(kind)
    if d is None:
        return
    assert d["inputs"] == sum(_count(a, b) for a, b in parts), (d["inputs"], [_count(a, b) for a, b in parts])


def test_numpy_wide_enumeration_counts():
    d = ch.load("np_expf32_rel_wide_rig")
    if d is None:
        return
    assert d["inputs"] == 2 * (int(np.array(64.0, np.float32).view(np.uint32)) + 1)       # +0 and -0 included


def test_rigorous_and_expl_characterizations_agree():
    """Two references (x87 expl; interval enclosure) on the same exhaustive enumeration: the measured maxima differ
    by at most the expl error assumed before (2^-40) - the old premise was conservative, not wrong."""
    a, b = ch.load("expf_rel"), ch.load("expf_rel_rig")
    if a is None or b is None:
        return
    assert abs(a["max_rel_error"] - b["max_rel_error"]) <= 2.0 ** -40
    assert b["max_rel_error"] >= a["max_rel_error"] - 2.0 ** -50


def test_worst_point_recomputed_at_50_digits():
    d = ch.load("expf_rel_rig")
    if d is None:
        return
    t = np.float32(d["parts"][0]["at"])
    import ctypes
    libm = ctypes.CDLL("libm.so.6")
    libm.expf.restype, libm.expf.argtypes = ctypes.c_float, [ctypes.c_float]
    v = libm.expf(float(t))
    exact = mp.exp(mp.mpf(float(t)))
    rel = abs(mp.mpf(v) - exact) / exact
    # recorded = exact at that input + at most the enclosure width (~2^-48 relative, absolute here)
    assert rel <= mp.mpf(d["max_rel_error"]) <= rel + 4 * mp.mpf(2) ** -48


# ---- derivations use only verified premises ----

def test_softmax_proof_has_no_unverified_premise():
    der = derive_abs_bound(ComputeKernelSpec(name="s", op="softmax", dtype="float32", shape=(18,), contract=P32))
    if ch.load("expf_rel_rig") is None:
        assert der is None
        return
    assert not der.get("unverified_premises") and not any("A-expl" in a for a in der["assumptions"])


def test_softmax_without_rigorous_char_is_not_proven(monkeypatch):
    real = ch.load
    monkeypatch.setattr(ch, "load", lambda kind, **k: None if kind.endswith("_rig") else real(kind, **k))
    assert derive_abs_bound(ComputeKernelSpec(name="s", op="softmax", dtype="float32", shape=(18,), contract=P32)) is None
    from runtime.cross_platform import composite_block_derivation
    assert composite_block_derivation(16)["status"] == "UNVERIFIED"


def test_old_expl_bound_declares_its_premise():
    assert nb.softmax_bound(18, Fr(6, 10 ** 8))["unverified_premises"] == ["A-expl"]


# ---- bounds re-derived in mpmath interval arithmetic from the written model ----

def _iv_rmsnorm(n, bw):
    iv = mp.iv
    iv.dps = 50
    u, u64 = iv.mpf(2) ** -24, iv.mpf(2) ** -53
    g = lambda k, uu: k * uu / (1 - k * uu)
    beta_k = (1 + g(n - 1, u64)) * (1 + u64) ** 2 - 1
    rho_k = (1 + u64) ** 3 / (iv.sqrt(1 - beta_k) * (1 - u64)) - 1
    beta_r = (1 + g(n, u64)) * (1 + u64) ** 2 - 1
    rho_r = (1 + u64) ** 3 / (iv.sqrt(1 - beta_r) * (1 - u64)) - 1
    emax = bw * iv.sqrt(n)
    return (((1 + u) * (1 + rho_k) - 1) + ((1 + u) * (1 + rho_r) - 1)) * emax


@pytest.mark.parametrize("n", [2, 18, 64, 130, 1024])
def test_rmsnorm_bound_not_below_interval_rederivation(n):
    lib = nb.rmsnorm_f64acc_bound(n)["bound"]
    ind = _iv_rmsnorm(n, 2)
    assert mp.mpf(lib.numerator) / lib.denominator >= _up(ind) * (1 - mp.mpf(10) ** -30)


def test_softmax_bound_not_below_interval_rederivation():
    d = ch.load("expf_rel_rig")
    if d is None:
        return
    iv = mp.iv
    iv.dps = 50
    rho = iv.mpf(d["max_rel_error"])
    u, u64, enc = iv.mpf(2) ** -24, iv.mpf(2) ** -53, iv.mpf(2) ** -48
    for n in (2, 18, 130):
        th = iv.mpf(max(_up((1 + rho) * iv.exp(4 * u) - 1), _up(1 - (1 - rho) * iv.exp(-4 * u))))
        g = (n - 1) * u / (1 - (n - 1) * u)
        rk = max(_up((1 + th) * (1 + u) / ((1 - th) * (1 - g)) - 1), _up(1 - (1 - th) * (1 - u) / ((1 + th) * (1 + g))))
        gr = n * u64 / (1 - n * u64)
        rr = _up((1 + enc + u64) * (1 + u64) / ((1 - enc - u64) * (1 - gr)) - 1)
        ind = rk + rr + _up(u) * (1 + rr)
        lib = nb.softmax_bound(n, Fr(float(d["max_rel_error"])), rigorous=True)["bound"]   # exact binary value, as the library uses
        assert mp.mpf(lib.numerator) / lib.denominator >= ind * (1 - mp.mpf(10) ** -30), n


@pytest.mark.parametrize("n", [3, 77, 257])
def test_dot_and_gemm_bounds_match_higham_independently(n):
    u = 2.0 ** -24
    g = n * u / (1 - n * u)
    dot = derive_abs_bound(ComputeKernelSpec(name="d", op="dot_product", dtype="float32", shape=(n,), contract=P32))
    assert dot["bound"] >= 2 * g * n * 2.0 * 2.0 * (1 - 1e-12)
    mm = derive_abs_bound(ComputeKernelSpec(name="m", op="matmul_2d", dtype="float32", shape=(3, 4, n), contract=P32))
    assert mm["bound"] >= 2 * g * n * 1.0 * 1.0 * (1 - 1e-12)


# ---- references against 50-digit evaluation ----

def test_references_within_their_claimed_error():
    rng = np.random.default_rng(1616)
    for _ in range(20):
        n = 18
        x = rng.uniform(-2, 2, n).astype(np.float32)
        s = reference_execute(ComputeKernelSpec(name="s", op="softmax", dtype="float32", shape=(n,), contract=P32), {"a": x})
        ex = [mp.exp(mp.mpf(float(v)) - mp.mpf(float(x.max()))) for v in x]
        tot = mp.fsum(ex)
        rel_r = 2 * U64 * n + U * 1.0001                   # float64 chain + one float32 rounding
        for i in range(n):
            p = ex[i] / tot
            assert abs(mp.mpf(float(s[i])) - p) <= rel_r * p, i
        w = rng.uniform(0.2, 2, n).astype(np.float32)
        r = reference_execute(ComputeKernelSpec(name="r", op="rmsnorm", dtype="float32", shape=(n,), contract=P32), {"a": x, "b": w})
        rms = mp.sqrt(mp.fsum(mp.mpf(float(v)) ** 2 for v in x) / n + mp.mpf(1e-6))
        for i in range(n):
            e = mp.mpf(float(x[i])) * mp.mpf(float(w[i])) / rms
            assert abs(mp.mpf(float(r[i])) - e) <= (U * 1.0001 + 8 * U64 * n) * abs(e) + mp.mpf(2) ** -149


# ---- domain, NaN, Inf, subnormal ----

def test_run_certified_refuses_inputs_outside_the_domain(tmp_path):
    k = select_and_build_universal_kernel(ComputeKernelSpec(name="dom", op="fma", dtype="float32", shape=(8,), contract=P32), tmp_path).compiled
    ok = {"a": np.ones(8, np.float32), "b": np.ones(8, np.float32), "c": np.ones(8, np.float32)}
    k.run_certified(ok)
    for bad, why in ((np.full(8, np.nan, np.float32), "NON_FINITE"), (np.full(8, np.inf, np.float32), "NON_FINITE"),
                     (np.full(8, 3.0, np.float32), "|x|>2.0")):
        with pytest.raises(ValueError, match=f"DOMAIN_VIOLATION:a:{why}"):
            k.run_certified(dict(ok, a=bad))


def test_subnormal_inputs_stay_within_bound(tmp_path):
    spec = ComputeKernelSpec(name="sub", op="rmsnorm", dtype="float32", shape=(64,), contract=P32)
    k = select_and_build_universal_kernel(spec, tmp_path).compiled
    x = np.full(64, np.float32(1e-40))                           # subnormal binary32
    x[0] = np.float32(-3e-39)
    w = np.full(64, np.float32(1.5))
    err = float(np.max(np.abs(k.run({"a": x, "b": w}).astype(np.float64) - reference_execute(spec, {"a": x, "b": w}).astype(np.float64))))
    assert err <= derive_abs_bound(spec)["bound"]


def test_measured_maxima_enter_the_bounds_as_their_exact_binary_value():
    """Found by the interval re-derivation: Fraction(repr(x)) can lie below the float x by half an ulp, so a bound
    built from it was below the measured maximum (relative ~1e-16). The library must use Fraction(x)."""
    import inspect
    import runtime.cross_platform as cp
    import runtime.universal_kernel as uk
    for mod in (uk, cp):
        src = inspect.getsource(mod)
        assert 'Fr(str(' not in src and 'Fr(repr(' not in src, mod.__name__
    x = 5.959911376356051e-08
    assert Fr(x) != Fr(repr(x))                       # the two differ for this measured value
