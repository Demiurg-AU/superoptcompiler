import shutil
import numpy as np
from optimizer.lean_differential_fuser import differential_check_against_lean
from runtime.onnx_execution_provider import SuperOptExecutionProvider, evaluate_mxfp4_outlier_crest_guard
from verifier.nonlinear_taylor_ulp import estimate_nonlinear_taylor_error_bound, verify_shared_memory_swizzle_model

def test_v250_taylor_estimate_and_non_vacuous_swizzle_mutants():
    r_silu = estimate_nonlinear_taylor_error_bound("silu", input_bound=4.0, input_delta=1e-4, dtype="f32")
    assert r_silu["verdict"] == "ESTIMATE"
    assert r_silu["estimated_nonlinear_error_bound"] < 2e-4

    r_none = verify_shared_memory_swizzle_model("none")
    assert r_none["verdict"] == "FAIL"
    assert r_none["bank_conflicts_proven_zero"] is False

    r_bad = verify_shared_memory_swizzle_model("xor_row_bit0")
    assert r_bad["verdict"] == "FAIL"
    assert r_bad["bank_conflicts_proven_zero"] is False

    r_good = verify_shared_memory_swizzle_model("xor_row_bit2")
    assert r_good["verdict"] == "PASS"
    assert r_good["bank_conflicts_proven_zero"] is True
    assert r_good["independent_verification"]["verdict"] == "PASS"

    rng = np.random.default_rng(2501)
    normal_x = rng.normal(0.0, 1.0, size=(256,))
    outlier_x = normal_x.copy()
    outlier_x[0] = 50.0
    assert evaluate_mxfp4_outlier_crest_guard(normal_x)["safe_for_mxfp4_fastpath"] is True
    assert evaluate_mxfp4_outlier_crest_guard(outlier_x)["selected_precision"] == "FP16_SAFE_FALLBACK"

    ep = SuperOptExecutionProvider()
    part = ep.get_capability([
        {"name": "n0", "op_type": "RMSNorm"},
        {"name": "n1", "op_type": "MatMul"},
        {"name": "n2", "op_type": "CustomTopK"},
        {"name": "n3", "op_type": "Attention"},
    ])
    assert part["claimed_by_superopt"] == 3
    assert part["fallback_nodes"] == 1

def test_differential_python_fuser_matches_lean4_verified_model():
    res = differential_check_against_lean(num_samples=25, seed=42)
    if shutil.which("lean"):
        assert res["verdict"] == "PASS"
        assert res["samples_verified"] == 25
    else:
        assert res["verdict"] == "ABSTAIN"
