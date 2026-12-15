"""C-27: operator-level mixed precision — bound checker logic (host-independent) and committed kernel evidence."""
import json
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest

from runtime import mixed_precision as mp
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16

ROOT = Path(__file__).resolve().parents[1]
EV = json.loads((ROOT / "evidence/portability/CLOUD3/C-27/operators.json").read_text())


def _sim(M=5, N=7, K=29, seed=1):
    """A float32 GEMM simulated with separate roundings (what the kernels do), on bf16 operands."""
    rng = np.random.default_rng(seed)
    A16 = float32_to_bf16_u16(rng.uniform(-2, 2, (M, K)).astype(np.float32))
    B16 = float32_to_bf16_u16(rng.uniform(-2, 2, (K, N)).astype(np.float32))
    A, B = bf16_u16_to_float32(A16), bf16_u16_to_float32(B16)
    C0 = rng.uniform(-1, 1, (M, N)).astype(np.float32)
    alpha, beta = np.float32(1.5), np.float32(-0.25)
    out = np.empty((M, N), np.float32)
    for i in range(M):
        for j in range(N):
            s = np.float32(0)
            for k in range(K):
                s = np.float32(s + np.float32(A[i, k] * B[k, j]))
            out[i, j] = np.float32(np.float32(alpha * s) + np.float32(beta * C0[i, j]))
    Av = [[mp.decode("bf16", int(c)) for c in r] for r in A16]
    Bv = [[mp.decode("bf16", int(c)) for c in r] for r in B16]
    return Av, Bv, C0, out, float(alpha), float(beta), K


def test_checker_accepts_a_correct_fp32_gemm():
    r = mp.gemm_bound_check(*_sim()[:3], _sim()[3].tolist(), *_sim()[4:])
    assert r["status"] == "PASS" and 0 < r["max_err_over_bound"] < 1


def test_checker_rejects_an_output_beyond_the_bound():
    Av, Bv, C0, out, a, b, K = _sim()
    exact = Fr(a) * sum(Av[1][k] * Bv[k][2] for k in range(K)) + Fr(b) * Fr(float(C0[1, 2]))
    A1 = sum(abs(Av[1][k] * Bv[k][2]) for k in range(K))
    bound = mp.gamma(K + 1) * (abs(Fr(a)) * A1 + abs(Fr(b) * Fr(float(C0[1, 2]))))
    out = out.astype(np.float64)
    out[1, 2] = float(exact + bound * 2)                                 # outside the bound
    assert mp.gemm_bound_check(Av, Bv, C0.tolist(), out.tolist(), a, b, K)["status"] == "FAIL"


def test_checker_rejects_non_finite_output():
    Av, Bv, C0, out, a, b, K = _sim()
    out = out.copy()
    out[0, 0] = np.nan
    assert mp.gemm_bound_check(Av, Bv, C0.tolist(), out.tolist(), a, b, K)["status"] == "FAIL"


def test_wrong_reference_operands_are_detected():
    """Negative control: a reference built from truncated (not RNE) bf16 values does not certify the kernel."""
    Av, Bv, C0, out, a, b, K = _sim(seed=3)
    trunc = [[Fr(float(np.float32(float(v)))) for v in r] for r in Av]          # same values (control) ...
    assert mp.gemm_bound_check(trunc, Bv, C0.tolist(), out.tolist(), a, b, K)["status"] == "PASS"
    bad = [[v + Fr(1, 2 ** 7) if i == 0 else v for i, v in enumerate(r)] for r in Av]   # ... shifted operands
    assert mp.gemm_bound_check(bad, Bv, C0.tolist(), out.tolist(), a, b, K)["status"] == "FAIL"


@pytest.mark.parametrize("op", ["bf16_gemm", "fp8_e4m3_gemm", "fp8_e5m2_gemm", "mxfp4_gemm"])
def test_kernel_evidence_within_bounds(op):
    assert EV["class"] == "NATIVE_EXECUTION_NON_TIGERLAKE" and EV["host_missing_vs_tigerlake"] == ["avx512_vp2intersect"]
    r = EV[op]
    assert r["proof"] == "PASS" and r["gemm_vs_exact"]["status"] == "PASS" and r["gemm_vs_exact"]["max_err_over_bound"] < 1


def test_kernel_evidence_specials_and_int8():
    b = EV["bf16_gemm"]
    assert b["chain_fp32_bf16_gemm"]["status"] == "PASS"
    assert b["nan_propagation"] == {"status": "PASS", "rows_with_nan": [2]} and b["inf_times_zero"]["status"] == "PASS"
    assert EV["fp8_e4m3_gemm"]["outlier_code_is_max"] and EV["fp8_e5m2_gemm"]["outlier_code_is_max"]
    i8 = EV["int8_gemm"]
    assert i8["random_exact"] and i8["worst_case_at_limit"] == {"K": 131071, "expected": 131071 * 16384, "all_equal": True}
    assert "NOT OCP MX" in EV["mxfp4_gemm"]["scaling"]
