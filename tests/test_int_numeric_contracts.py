"""INT S07-F03/F04: honest numerical certificates.

PROVEN_BOUNDED only with a derivation (recorded with the certificate); otherwise EMPIRICALLY_BOUNDED, which
never satisfies an estimated or proven request. Error kinds (ulp/abs/rel) are explicit. The composite
transformer bound without a composition theorem is UNVERIFIED. Derived bounds are checked on domain-edge
inputs (soundness smoke test, not a proof)."""
from __future__ import annotations

import itertools
import json
import subprocess
import sys

import numpy as np
import pytest

from runtime.cross_platform import build_certified_transformer_block
from runtime.hw.contracts import Contract, satisfies
from runtime.hw.dispatch import BackendRefused
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import (
    ComputeKernelSpec,
    compile_and_certify_kernel,
    derive_abs_bound,
    reference_execute,
)

REF = "scalar_reference"


def _c(mode, eps=None, kind="abs"):
    return Contract(mode, eps_ulp=eps, reference=REF, error_kind=kind)


def _spec(op, dtype, shape, mode="PROVEN_BOUNDED", eps=1e-5):
    return ComputeKernelSpec(name=f"n_{op}_{dtype}", op=op, dtype=dtype, shape=shape, contract=_c(mode, eps))


# ---- contract order ----

def test_empirical_never_satisfies_estimated_or_proven():
    emp = _c("EMPIRICALLY_BOUNDED", 1e-9)
    assert not satisfies(emp, _c("PROVEN_BOUNDED", 1.0))[0]
    assert not satisfies(emp, _c("ESTIMATED_BOUNDED", 1.0))[0]
    assert satisfies(emp, _c("EMPIRICALLY_BOUNDED", 1e-6))[0]
    assert satisfies(_c("PROVEN_BOUNDED", 1e-9), _c("EMPIRICALLY_BOUNDED", 1e-6))[0]


def test_error_kinds_must_match_unless_exact():
    assert not satisfies(_c("PROVEN_BOUNDED", 1e-9, "abs"), _c("PROVEN_BOUNDED", 1.0, "ulp"))[0]
    assert not satisfies(_c("PROVEN_BOUNDED", 1e-9, "abs"), _c("PROVEN_BOUNDED", 1.0, "rel"))[0]
    assert satisfies(_c("PROVEN_BOUNDED", 0.0, "abs"), _c("PROVEN_BOUNDED", 0.5, "ulp"))[0]
    with pytest.raises(ValueError, match="UNKNOWN_ERROR_KIND"):
        Contract("PROVEN_BOUNDED", eps_ulp=1.0, reference=REF, error_kind="percent")


def test_order_is_preorder_on_extended_domain():
    dom = [Contract("BIT_EXACT@cross", frozenset({REF, "b1"})), Contract("BIT_EXACT@backend"), Contract("UNVERIFIED")]
    for m, e, k, r in itertools.product(("PROVEN_BOUNDED", "ESTIMATED_BOUNDED", "EMPIRICALLY_BOUNDED"),
                                        (0.0, 1.0, 2.0), ("ulp", "abs", "rel"), (REF, "b1")):
        dom.append(Contract(m, eps_ulp=e, reference=r, error_kind=k))
    s = {(i, j): satisfies(h, w)[0] for i, h in enumerate(dom) for j, w in enumerate(dom)}
    assert all(s[i, i] for i in range(len(dom)))
    n = len(dom)
    bad = [(a, b, c) for a in range(n) for b in range(n) for c in range(n) if s[a, b] and s[b, c] and not s[a, c]]
    assert not bad, bad[:3]


# ---- derivations ----

@pytest.mark.parametrize("op,dtype,shape", [("elementwise_add", "float32", (9,)), ("elementwise_mul", "float64", (9,)),
                                            ("fma", "float32", (9,)), ("dot_product", "float64", (33,)),
                                            ("matmul_2d", "float64", (3, 4, 5)), ("rope", "float32", (8,))])
def test_derivation_exists_for_arithmetic_ops(op, dtype, shape):
    d = derive_abs_bound(_spec(op, dtype, shape))
    assert d is not None and d["bound"] >= 0 and d["theorem"]


@pytest.mark.parametrize("op", ["silu", "fused_swiglu", "softmax", "rmsnorm"])
def test_no_derivation_for_libm_or_reordered_ops(op):
    # C-03: float32 now has derivations (exhaustive / analytic, conditional on the machine); float64 has none
    assert derive_abs_bound(_spec(op, "float64", (8,))) is None


def test_dot_bound_value_is_higham():
    u = 2.0 ** -53
    n = 33
    g = n * u / (1 - n * u)
    assert derive_abs_bound(_spec("dot_product", "float64", (n,)))["bound"] == pytest.approx(2 * g * n * 2.0 * 2.0, rel=1e-12, abs=0)


def _g(n, u):
    return n * u / (1 - n * u)


@pytest.mark.parametrize("op,dtype,shape,expected", [
    ("matmul_2d", "float64", (3, 4, 5), 2 * _g(5, 2.0 ** -53) * 5 * 1.0 * 1.0),
    ("fma", "float32", (9,), 16 * 2.0 ** -24 + 4 * 2.0 ** -48),
    ("rope", "float32", (8,), (_g(2, 2.0 ** -24) + 2.0 ** -24 * (1 + _g(2, 2.0 ** -53)) + _g(2, 2.0 ** -53)) * 4.0),
    ("elementwise_add", "float32", (9,), 0.0),
])
def test_bound_values_recomputed_independently(op, dtype, shape, expected):
    assert derive_abs_bound(_spec(op, dtype, shape))["bound"] == pytest.approx(expected, rel=1e-12, abs=0)


# ---- certificate issuance ----

def test_matmul_f64_proven_with_derivation_recorded(tmp_path):
    k = compile_and_certify_kernel(_spec("matmul_2d", "float64", (19, 23, 17), eps=1e-12), tmp_path, profile="scalar_c")
    assert k.certified_contract.mode == "PROVEN_BOUNDED" and k.certified_contract.error_kind == "abs"
    assert k.derivation["bound"] <= 1e-12 and k.empirical["max_abs_error"] <= k.derivation["bound"]


def test_silu_proven_request_refused(tmp_path):
    # C-03: float32 SiLU may now be proven on a characterized machine; float64 SiLU has no derivation anywhere
    with pytest.raises(ValueError, match="CONTRACT_NOT_SATISFIED"):
        compile_and_certify_kernel(_spec("silu", "float64", (131,), eps=1e-12), tmp_path, profile="scalar_c")


def test_silu_empirical_request_satisfied_and_labelled(tmp_path):
    k = compile_and_certify_kernel(_spec("silu", "float64", (131,), mode="EMPIRICALLY_BOUNDED", eps=1e-12), tmp_path, profile="scalar_c")
    assert k.certified_contract.mode == "EMPIRICALLY_BOUNDED" and k.derivation is None          # C-03: float64
    assert k.empirical["samples"] == 131 and k.empirical["max_abs_error"] <= 1e-12


def test_proven_but_too_loose_bound_is_refused(tmp_path):
    """float32 dot of length 257 on [-2,2]x[0.2,2]: Higham bound ~3e-2 > 1e-5 requested."""
    assert derive_abs_bound(_spec("dot_product", "float32", (257,)))["bound"] > 1e-5
    with pytest.raises(ValueError, match="CONTRACT_NOT_SATISFIED"):
        compile_and_certify_kernel(_spec("dot_product", "float32", (257,)), tmp_path, profile="scalar_c")


@pytest.mark.parametrize("op,dtype,shape", [("dot_product", "float32", (257,)), ("matmul_2d", "float32", (7, 9, 64)),
                                            ("fma", "float32", (64,)), ("rope", "float32", (64,))])
def test_derived_bound_holds_on_domain_edge_inputs(tmp_path, op, dtype, shape):
    spec = _spec(op, dtype, shape, mode="EMPIRICALLY_BOUNDED", eps=1.0)
    k = compile_and_certify_kernel(spec, tmp_path, profile="avx2_generic")
    bound = derive_abs_bound(spec)["bound"]
    rng = np.random.default_rng(4242)
    worst = 0.0
    for trial in range(20):
        if op == "matmul_2d":
            m, n, kk = shape
            a = (rng.choice([-1.0, 1.0], size=(m, kk)) * (1 - rng.uniform(0, 1e-3, size=(m, kk)))).astype(dtype)
            b = (np.ones((kk, n)) * (1 - rng.uniform(0, 1e-3, size=(kk, n)))).astype(dtype)
            inp = {"a": a, "b": b}
        elif op == "rope":
            ang = rng.uniform(-3.14, 3.14, size=(shape[0] // 2,))
            inp = {"a": (rng.choice([-2.0, 2.0], size=shape) * (1 - rng.uniform(0, 1e-3, size=shape))).astype(dtype),
                   "b": np.cos(ang).astype(dtype), "c": np.sin(ang).astype(dtype)}
        else:
            a = (2.0 * (1 - rng.uniform(0, 1e-3, size=shape))).astype(dtype)      # all positive, near the edge
            b = (2.0 * (1 - rng.uniform(0, 1e-3, size=shape))).astype(dtype)
            c = (rng.choice([-2.0, 2.0], size=shape)).astype(dtype)
            inp = {"a": a, "b": b, "c": c}
        got = k.run(inp).astype(np.float64)
        ref = reference_execute(spec, inp).astype(np.float64)
        worst = max(worst, float(np.max(np.abs(got - ref))))
    assert worst <= bound, (worst, bound)


# ---- dispatch, composite, cli ----

def test_dispatch_refuses_proven_rmsnorm_and_accepts_empirical(tmp_path):
    # C-11 (addendum, registered after the run): the binary64-accumulating kernel proves 1e-5 up to n = 1024;
    # the refusal property is kept on an instance whose proven bound still exceeds the contract (n = 4096: 1.53e-5).
    with pytest.raises(BackendRefused):
        select_and_build_universal_kernel(_spec("rmsnorm", "float32", (4096,)), tmp_path / "p", compile_binary=False)
    r = select_and_build_universal_kernel(_spec("rmsnorm", "float32", (4096,), mode="EMPIRICALLY_BOUNDED"), tmp_path / "e",
                                          compile_binary=True)
    assert r.compiled.certified_contract.mode == "EMPIRICALLY_BOUNDED"


def test_composite_block_is_unverified_but_runs(tmp_path, monkeypatch):
    # C-12 (registered): the composition theorem certifies the block on a characterized machine; the premise
    # "no derivation available" is now explicit (wide exp characterizations absent -> UNVERIFIED).
    from runtime import numeric_characterization as ch
    real = ch.load
    monkeypatch.setattr(ch, "load", lambda kind, **m: None if "_wide" in kind else real(kind, **m))   # C-16: *_wide_rig too
    block = build_certified_transformer_block(dim=16, out_dir=tmp_path, dtype="float32")
    assert block.composite_contract.mode == "UNVERIFIED"
    cert = block.to_certificate()
    assert cert["composite_contract"]["mode"] == "UNVERIFIED"
    rng = np.random.default_rng(16)
    ang = rng.uniform(-3.14, 3.14, size=(8,))
    inputs = {"x": rng.uniform(-2, 2, 16).astype(np.float32), "norm_weight": rng.uniform(0.5, 1.5, 16).astype(np.float32),
              "cos": np.cos(ang).astype(np.float32), "sin": np.sin(ang).astype(np.float32),
              "up_proj": rng.uniform(-1.5, 1.5, 16).astype(np.float32)}
    assert np.all(np.isfinite(block.run(inputs)))


def test_cli_select_backend_contract_option():
    def run(*extra):
        # C-03: softmax float32 is now provable on a characterized machine. C-11: rmsnorm with binary64 accumulation
        # proves 1e-5 up to n = 1024; n = 4096 (bound 1.53e-5) keeps the refusal case.
        return subprocess.run([sys.executable, "-m", "runtime.cli", "select-backend", "--op", "rmsnorm",
                               "--dtype", "float32", "--dim", "4096", *extra], capture_output=True, text=True)
    ok = run()
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["selected_profile"]
    assert run("--contract", "PROVEN_BOUNDED").returncode != 0
