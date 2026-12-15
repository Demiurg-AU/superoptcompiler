"""C-11: float32 RMSNorm with binary64 accumulation. The counterexample that broke the float32-accumulating kernel
is kept as a negative control; the new kernel meets PROVEN abs 1e-5 at n = 64 and 130 with a derived bound."""
import ctypes
import subprocess
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest

from runtime import numeric_bounds as nb
from runtime.hw.contracts import Contract
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec, derive_abs_bound, emit_portable_c_kernel, reference_execute

REQ = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
OLD_KERNEL = r"""
#include <stddef.h>
extern float sqrtf(float);
void k(const float * restrict a, const float * restrict w, float * restrict out, size_t n) {
    if (n == 0) return;
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) { ss += a[i] * a[i]; }
    float scale = 1.0f / sqrtf(ss / (float)n + 1e-06f);
    for (size_t i = 0; i < n; ++i) { out[i] = a[i] * scale * w[i]; }
}
"""


def _adversarial(n):
    x = np.full(n, 4.8e-4, np.float32)
    x[0] = 2.0                                  # every later square is below half an ulp of acc = 4
    return x, np.full(n, 2.0, np.float32)


def _spec(n):
    return ComputeKernelSpec(name=f"c11_{n}", op="rmsnorm", dtype="float32", shape=(n,), contract=REQ)


@pytest.mark.parametrize("n", [64, 130])
def test_old_float32_accumulation_really_violated_1e5(tmp_path, n):
    src, so = tmp_path / "old.c", tmp_path / "old.so"
    src.write_text(OLD_KERNEL)
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", str(src), "-o", str(so), "-lm"], check=True)
    x, w = _adversarial(n)
    out = np.zeros(n, np.float32)
    P = ctypes.POINTER(ctypes.c_float)
    ctypes.CDLL(str(so)).k(x.ctypes.data_as(P), w.ctypes.data_as(P), out.ctypes.data_as(P), ctypes.c_size_t(n))
    err = float(np.max(np.abs(out.astype(np.float64) - reference_execute(_spec(n), {"a": x, "b": w}).astype(np.float64))))
    assert err > 1e-5 and err <= float(nb.rmsnorm_bound(n)["bound"]), err


@pytest.mark.parametrize("profile", ["scalar_c", "avx2_generic", "avx512_generic"])
@pytest.mark.parametrize("n", [64, 130])
def test_new_kernel_meets_the_contract_on_the_counterexample(tmp_path, profile, n):
    from runtime.universal_dispatch import host_can_execute
    if not host_can_execute(profile)[0]:
        with pytest.raises(Exception):
            select_and_build_universal_kernel(_spec(n), tmp_path, forced=profile)
        return
    res = select_and_build_universal_kernel(_spec(n), tmp_path, forced=profile)
    assert res.compiled.certified_contract == REQ
    x, w = _adversarial(n)
    got = res.compiled.run({"a": x, "b": w}).astype(np.float64)
    err = float(np.max(np.abs(got - reference_execute(_spec(n), {"a": x, "b": w}).astype(np.float64))))
    assert err <= derive_abs_bound(_spec(n))["bound"] <= 1e-5


def test_kernel_accumulates_in_binary64_with_reference_eps():
    src = emit_portable_c_kernel(_spec(8), symbol="k")
    assert "double ss = 0.0" in src and "1e-06);" in src and "1e-06f" not in src


@pytest.mark.parametrize("n", [1, 2, 18, 64, 130, 1024])
def test_bound_is_derived_and_z3_confirms_the_factor(n):
    b = nb.rmsnorm_f64acc_bound(n)
    assert b["bound"] > 0 and b["rel_kernel"] < 2 * nb.U and b["rel_reference"] < 2 * nb.U
    assert nb.z3_check_rmsnorm_f64acc_factor(n)["status"] == "UNSAT"


def test_z3_rejects_a_too_small_factor(monkeypatch):
    real = nb.rmsnorm_f64acc_bound
    monkeypatch.setattr(nb, "rmsnorm_f64acc_bound", lambda n, **k: dict(real(n), rho64_kernel=real(n)["rho64_kernel"] / 4))
    assert nb.z3_check_rmsnorm_f64acc_factor(130)["status"] == "SAT"


@pytest.mark.parametrize("n", [2, 18, 64, 130])
def test_random_inputs_within_bound(tmp_path, n):
    res = select_and_build_universal_kernel(_spec(n), tmp_path)
    rng = np.random.default_rng(1100 + n)
    bound = derive_abs_bound(_spec(n))["bound"]
    for _ in range(50):
        x = rng.uniform(-2, 2, n).astype(np.float32)
        w = rng.uniform(0.2, 2, n).astype(np.float32)
        got = res.compiled.run({"a": x, "b": w}).astype(np.float64)
        assert float(np.max(np.abs(got - reference_execute(_spec(n), {"a": x, "b": w}).astype(np.float64)))) <= bound


def test_bound_includes_the_reference_term():
    b = nb.rmsnorm_f64acc_bound(130)
    assert b["bound"] >= (b["rel_kernel"] + b["rel_reference"]) * b["E_max"] and b["rel_reference"] > nb.U
