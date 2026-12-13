import numpy as np
from runtime.onnx_execution_provider import SuperOptExecutionProvider, evaluate_mxfp4_outlier_crest_guard
from verifier.nonlinear_taylor_ulp import prove_nonlinear_taylor_error_bound, prove_xor_swizzle_bank_conflict_free

def test_v250_taylor_ulp_xor_swizzle_and_onnx_ep():
    r_silu = prove_nonlinear_taylor_error_bound("silu", input_bound=4.0, input_delta=1e-4, dtype="f32")
    assert r_silu["verdict"] == "PASS"
    assert r_silu["certified_nonlinear_error_bound"] < 2e-4

    r_swz = prove_xor_swizzle_bank_conflict_free(16, 16)
    assert r_swz["verdict"] == "PASS"
    assert r_swz["bank_conflicts_proven_zero"] is True
    assert r_swz["independent_verification"]["verdict"] == "PASS"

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
