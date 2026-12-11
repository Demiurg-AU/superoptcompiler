import json
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16
from verifier.ieee754_ulp_verifier import prove_ieee754_dot_product_error_bound

def test_ieee754_qf_fp_and_higham_ulp_bounds_hold_empirically():
    p_f32 = prove_ieee754_dot_product_error_bound(k_len=128, dtype="f32", max_abs_input=2.0)
    assert p_f32["verdict"] == "PASS"
    assert p_f32["ieee754_nan_inf_free_proven"] is True
    assert p_f32["independent_verification"]["qf_fp"]["verdict"] == "PASS"
    assert p_f32["independent_verification"]["qf_nra"]["verdict"] == "PASS"

    rng = np.random.default_rng(1601)
    A = rng.uniform(-2.0, 2.0, size=(2000, 128))
    B = rng.uniform(-2.0, 2.0, size=(2000, 128))
    exact_f64 = np.sum(A * B, axis=-1)
    approx_f32 = np.sum(A.astype(np.float32) * B.astype(np.float32), axis=-1, dtype=np.float32).astype(np.float64)
    max_obs_f32 = float(np.max(np.abs(approx_f32 - exact_f64)))
    assert max_obs_f32 <= p_f32["certified_max_abs_rounding_error"]

    p_bf16 = prove_ieee754_dot_product_error_bound(k_len=32, dtype="bf16", max_abs_input=2.0)
    assert p_bf16["verdict"] == "PASS"
    A16 = bf16_u16_to_float32(float32_to_bf16_u16(A[:, :32].astype(np.float32))).astype(np.float64)
    B16 = bf16_u16_to_float32(float32_to_bf16_u16(B[:, :32].astype(np.float32))).astype(np.float64)
    exact_32 = np.sum(A16 * B16, axis=-1)
    acc = np.zeros(2000, dtype=np.float32)
    for k in range(32):
        prod = bf16_u16_to_float32(float32_to_bf16_u16((A16[:, k] * B16[:, k]).astype(np.float32)))
        acc = bf16_u16_to_float32(float32_to_bf16_u16((acc + prod).astype(np.float32)))
    max_obs_bf16 = float(np.max(np.abs(acc.astype(np.float64) - exact_32)))
    assert max_obs_bf16 <= p_bf16["certified_max_abs_rounding_error"]

def test_cli_verify_ieee754_and_verify_smt2(tmp_path):
    cert = tmp_path / "ieee754.cert.json"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "verify-ieee754", "--k-len", "64", "--dtype", "f32", "--max-abs", "1.5", "--cert", str(cert)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(p1.stdout)["verdict"] == "PASS"
    p2 = subprocess.run([sys.executable, "-m", "runtime.cli", "verify-smt2", str(cert)], check=True, capture_output=True, text=True)
    assert json.loads(p2.stdout)["verdict"] == "PASS"
