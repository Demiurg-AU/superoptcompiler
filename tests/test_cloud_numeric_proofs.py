"""C-03: numerical contracts for SiLU, SwiGLU, Softmax, RMSNorm.

PROVEN_BOUNDED only from (a) exhaustive enumeration of the input domain through the exact kernel binary
(SiLU, SwiGLU) or (b) an analytic bound with exact rational arithmetic and a z3 cross-check (Softmax, RMSNorm),
under recorded conditions. On a machine without a matching characterization the certificate is EMPIRICAL."""
from fractions import Fraction as Fr

import numpy as np
import pytest

from runtime import numeric_bounds as nb
from runtime import numeric_characterization as ch
from runtime.hw.contracts import Contract
from runtime.universal_kernel import ComputeKernelSpec, compile_and_certify_kernel, derive_abs_bound, reference_execute
from runtime.universal_dispatch import best_host_profile

RHO = Fr(1, 2 ** 24)          # an upper bound of the measured rho (5.96e-8 < 2^-24) for machine-independent tests


def _spec(op, n, mode="PROVEN_BOUNDED", eps=1e-5):
    return ComputeKernelSpec(name=f"c03_{op}_{n}", op=op, dtype="float32", shape=(n,),
                             contract=Contract(mode, eps_ulp=eps, reference="scalar_reference", error_kind="abs"))


@pytest.mark.parametrize("n,ok", [(2, True), (18, True), (130, True)])
def test_softmax_bound_values(n, ok):
    assert (nb.softmax_bound(n, RHO)["bound"] <= Fr(1, 10 ** 5)) == ok


@pytest.mark.parametrize("n,ok", [(2, True), (18, True), (64, False), (130, False)])
def test_rmsnorm_bound_values(n, ok):
    assert (nb.rmsnorm_bound(n)["bound"] <= Fr(1, 10 ** 5)) == ok


@pytest.mark.parametrize("n", [2, 18, 130])
def test_z3_confirms_the_relative_factors(n):
    assert nb.z3_check_softmax_factor(n, RHO)["status"] == "UNSAT"
    assert nb.z3_check_rmsnorm_factor(n)["status"] == "UNSAT"


def test_z3_refutes_a_too_small_factor(monkeypatch):
    """Negative control: halve the claimed kernel factor -> the same z3 query finds a counterexample."""
    real = nb.rmsnorm_bound
    monkeypatch.setattr(nb, "rmsnorm_bound", lambda n, **k: dict(real(n), rel_kernel=real(n)["rel_kernel"] / 2))
    assert nb.z3_check_rmsnorm_factor(18)["status"] == "SAT"


def _adversarial(op, n, rng):
    if op == "softmax":
        cases = [np.full(n, 2.0), np.r_[2.0, np.full(n - 1, -2.0)], rng.uniform(-2, 2, n), np.linspace(-2, 2, n)]
        return [{"a": c.astype(np.float32)} for c in cases]
    cases = [np.full(n, 1e-30), np.r_[2.0, np.full(n - 1, 1e-20)], rng.uniform(-2, 2, n), np.full(n, -2.0)]
    return [{"a": c.astype(np.float32), "b": np.full(n, 2.0, np.float32)} for c in cases]


@pytest.mark.parametrize("op", ["softmax", "rmsnorm"])
@pytest.mark.parametrize("n", [2, 18, 130])
def test_analytic_bound_holds_on_adversarial_inputs(tmp_path, op, n):
    spec = _spec(op, n, mode="EMPIRICALLY_BOUNDED", eps=1.0)
    k = compile_and_certify_kernel(spec, tmp_path, profile=best_host_profile())
    bound = float(nb.softmax_bound(n, RHO)["bound"] if op == "softmax" else nb.rmsnorm_bound(n)["bound"])
    rng = np.random.default_rng(n)
    worst = max(float(np.max(np.abs(k.run(i).astype(np.float64) - reference_execute(spec, i).astype(np.float64))))
                for i in _adversarial(op, n, rng))
    assert worst <= bound, (worst, bound)


def _matches(kind, **kw):
    return ch.load(kind, **kw) is not None


@pytest.mark.parametrize("op,n", [("silu", 131), ("fused_swiglu", 130), ("softmax", 130), ("rmsnorm", 18)])
def test_certificate_is_proven_only_with_a_matching_characterization(tmp_path, op, n):
    prof = best_host_profile()
    need = {"silu": ("silu", {"profile": prof}), "fused_swiglu": ("fused_swiglu", {"profile": prof}),
            "softmax": ("expf_rel", {}), "rmsnorm": (None, {})}[op]
    available = need[0] is None or _matches(need[0], **need[1])
    if available:
        k = compile_and_certify_kernel(_spec(op, n), tmp_path, profile=prof)
        assert k.certified_contract.mode == "PROVEN_BOUNDED" and k.derivation["bound"] <= 1e-5
        assert k.empirical["max_abs_error"] <= k.derivation["bound"]
    else:
        with pytest.raises(ValueError, match="CONTRACT_NOT_SATISFIED"):
            compile_and_certify_kernel(_spec(op, n), tmp_path, profile=prof)


def test_other_machine_gets_no_proof(monkeypatch):
    cur = dict(ch.machine_conditions())
    monkeypatch.setattr(ch, "machine_conditions", lambda: dict(cur, libm_sha256="0" * 64))
    assert derive_abs_bound(_spec("softmax", 18)) is None
    assert derive_abs_bound(_spec("silu", 18)) is None
    assert derive_abs_bound(_spec("rmsnorm", 18)) is not None            # needs no machine characterization


def test_exhaustive_proof_is_bound_to_the_kernel_binary(tmp_path, monkeypatch):
    prof = best_host_profile()
    if not _matches("silu", profile=prof):
        assert derive_abs_bound(_spec("silu", 18), prof) is None
        return
    real = ch.load
    monkeypatch.setattr(ch, "load", lambda kind, **kw: (lambda d: d and dict(d, kernel_so_sha256="f" * 64))(real(kind, **kw)))
    with pytest.raises(ValueError, match="CONTRACT_NOT_SATISFIED"):
        compile_and_certify_kernel(_spec("silu", 131), tmp_path, profile=prof)


def test_stored_exhaustive_maximum_reproduces_on_a_subrange(tmp_path):
    prof = best_host_profile()
    c = ch.load("silu", profile=prof)
    if c is None:
        assert derive_abs_bound(_spec("silu", 18), prof) is None
        return
    from runtime.numeric_characterization.run import _run
    k = compile_and_certify_kernel(_spec("silu", 64, mode="EMPIRICALLY_BOUNDED", eps=1.0), tmp_path, profile=prof)
    x = np.arange(0x3FC00000, 0x3FC00000 + (1 << 20), dtype=np.uint32).view(np.float32)    # [1.5, ~1.56]
    sp = _spec("silu", x.size, mode="EMPIRICALLY_BOUNDED", eps=1.0)
    d = np.abs(_run(k, sp, {"a": x}).astype(np.float64) - reference_execute(sp, {"a": x}).astype(np.float64))
    assert float(d.max()) <= c["max_abs_diff_kernel_vs_reference"]


def test_stored_characterizations_for_this_machine_are_loadable():
    """Guard against a silently absent proof: every data file with THIS machine's key must load."""
    key = ch.conditions_key()
    files = sorted(ch.DATA.glob(f"*-{key}.json"))
    for f in files:
        stem = f.name[: -len(f"-{key}.json")]
        kind, _, prof = stem.partition("-")
        if kind == "fused":                                   # fused_swiglu-<profile>
            kind, prof = "fused_swiglu", stem[len("fused_swiglu-"):]
        assert ch.load(kind, **({"profile": prof} if prof else {})) is not None, f.name


@pytest.mark.parametrize("n", [2, 18, 130])
def test_softmax_bound_contains_every_error_source(n):
    """Necessary lower bound: the sum of positives alone can lose gamma_{n-1}, the division u, expf rho."""
    b = nb.softmax_bound(n, RHO)
    assert b["bound"] >= nb.gamma(n - 1) + nb.U + RHO
    first_order = 2 * (RHO + 4 * nb.U) + nb.U + nb.gamma(n - 1) + nb.U       # kernel (theta twice, u, gamma) + final rounding
    assert first_order <= b["bound"] <= first_order * Fr(101, 100)


@pytest.mark.parametrize("n", [2, 18, 130])
def test_rmsnorm_bound_contains_every_error_source(n):
    b = nb.rmsnorm_bound(n)
    first_order = (nb.gamma(n) / 2 + 6 * nb.U) * 2 * nb.sqrt_down(Fr(n))   # beta/2 = gamma/2 + u; d3..d6 4u; final rounding u
    assert first_order <= b["bound"] <= first_order * Fr(103, 100)
