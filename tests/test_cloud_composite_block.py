"""C-12: composite block certified by E_{i+1} <= eps_k + delta_r + L E_i. The test recomputes the chain
independently (floats, from the preregistered model) and runs the block on random and adversarial inputs."""
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

from runtime import numeric_bounds as nb
from runtime import numeric_characterization as ch
from runtime.cross_platform import build_certified_transformer_block, composite_block_derivation

G = ch.load("expf_rel_wide_rig")          # C-16: rigorous kinds
M = ch.load("np_expf32_rel_wide_rig")
u, u64 = 2.0 ** -24, 2.0 ** -53


def _independent(n, rho, rho_np, wb=1.5, upb=1.5):
    """Same model, written again in plain floats (upper-rounded by a 1e-9 factor at the end)."""
    g = lambda k, uu=u: k * uu / (1 - k * uu)
    r1 = nb.rmsnorm_f64acc_bound(n, bw=Fr(3, 2))
    E1 = float(r1["bound"])
    H1 = float(r1["E_max"]) + E1
    cs = 1.41422 * (1 + u)
    lin = cs * H1
    ek2, dr2 = g(2) * lin, (u * (1 + g(2, u64)) + g(2, u64)) * lin
    E2 = ek2 + dr2 + cs * E1
    H2 = cs * H1 + max(ek2, dr2)
    tmax = 2 * H2
    th = max((1 + rho) * math.exp(tmax * u) - 1, 1 - (1 - rho) * math.exp(-tmax * u))
    gn = g(n - 1)
    ek3 = max((1 + th) * (1 + u) / ((1 - th) * (1 - gn)) - 1, 1 - (1 - th) * (1 - u) / ((1 + th) * (1 + gn)))
    A = 2.0 ** -48                                  # C-16: reference exp enclosure half-width
    rr = (1 + A + u64) * (1 + u64) / ((1 - A - u64) * (1 - g(n, u64))) - 1
    dr3 = rr + u * (1 + rr)
    E3 = ek3 + dr3 + E2 / 2
    P = 1 + max(ek3, dr3)
    E4 = P * E2 + H2 * E3 + (2 * u + u64 * (1 + u)) * P * H2
    H4 = P * H2 * (1 + u) * (1 + u64)
    sr = lambda r: max((1 + u) ** 2 / ((1 - r) * (1 - u)) - 1, 1 - (1 - u) ** 2 / ((1 + r) * (1 + u)))
    E5 = sr(rho) * H4 * upb + sr(rho_np) * H4 * upb + (1 + 0.36788) * upb * E4
    return E5


def _need_chars():
    return G is not None and M is not None


@pytest.mark.parametrize("n", [16, 130])
def test_bound_matches_an_independent_recomputation(n):
    d = composite_block_derivation(n)
    if not _need_chars():
        assert d["status"] == "UNVERIFIED"
        return
    assert d["status"] == "PROVEN"
    ind = _independent(n, G["max_rel_error"], M["max_rel_error"])
    assert abs(d["eps"] - ind) <= 1e-9 * ind, (d["eps"], ind)


def test_domain_limit_gives_unverified():
    if not _need_chars():
        return
    d = composite_block_derivation(256)                 # softmax arguments reach 2 H2 > 64
    assert d["status"] == "UNVERIFIED" and "domain" in d["reason"]


def test_missing_characterization_gives_unverified(monkeypatch):
    monkeypatch.setattr(ch, "load", lambda kind, **k: None)
    assert composite_block_derivation(16)["status"] == "UNVERIFIED"


def test_numpy_simd_mismatch_gives_unverified(monkeypatch):
    if not _need_chars():
        return
    import runtime.numeric_characterization.run_wide as rw
    monkeypatch.setattr(rw, "numpy_simd", lambda: {"features": {}, "dispatch": ["OTHER"]})
    assert composite_block_derivation(16)["reason"] == "NUMPY_SIMD_DISPATCH_DIFFERS_FROM_CHARACTERIZATION"


def _inputs(n, rng, adversarial=False):
    ang = rng.uniform(-3.14, 3.14, n // 2)
    x = rng.uniform(-2, 2, n).astype(np.float32)
    w = rng.uniform(0.5, 1.5, n).astype(np.float32)
    up = rng.uniform(-1.5, 1.5, n).astype(np.float32)
    if adversarial:                                   # one dominant element, |c| = |s|, extreme weights
        x = np.full(n, 4.8e-4, np.float32)
        x[0] = 2.0
        w[:] = 1.5
        ang[:] = math.pi / 4
        up[:] = 1.5
    return {"x": x, "norm_weight": w, "cos": np.cos(ang).astype(np.float32), "sin": np.sin(ang).astype(np.float32), "up_proj": up}


@pytest.mark.parametrize("n", [16, 130])
def test_block_error_within_the_certified_bound(tmp_path, n):
    block = build_certified_transformer_block(dim=n, out_dir=tmp_path, dtype="float32")
    if not _need_chars():
        assert block.composite_contract.mode == "UNVERIFIED"
        return
    assert block.composite_contract.mode == "PROVEN_BOUNDED"
    eps = block.composite_contract.eps_ulp
    rng = np.random.default_rng(1200 + n)
    worst = 0.0
    for i in range(40):
        inp = _inputs(n, rng, adversarial=(i == 0))
        err = float(np.max(np.abs(block.run(inp).astype(np.float64) - block.reference_run(inp).astype(np.float64))))
        worst = max(worst, err)
    assert worst <= eps, (worst, eps)
    cert = block.to_certificate()
    assert cert["composite_derivation"]["status"] == "PROVEN" and set(cert["composite_derivation"]["stages"]) == \
        {"rmsnorm", "rope", "softmax", "gate", "swiglu"}


def test_softmax_inf_norm_lipschitz_is_half():
    rng = np.random.default_rng(7)
    for _ in range(200):
        z = rng.uniform(-40, 40, rng.integers(2, 64))
        p = np.exp(z - z.max())
        p /= p.sum()
        J = np.diag(p) - np.outer(p, p)
        assert np.abs(J).sum(axis=1).max() <= 0.5 + 1e-12


def test_silu_derivative_below_one_plus_inv_e():
    x = np.linspace(-80, 80, 2_000_001)
    s = 1 / (1 + np.exp(-x))
    d = s * (1 + x * (1 - s))
    assert float(np.max(np.abs(d))) <= 1 + 1 / math.e and float(nb.INV_E_UP) > 1 / math.e
