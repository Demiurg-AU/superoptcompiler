import shutil
from backend.cgc_mlir_exporter import GraphOpNode, TensorGraphIR, lower_graph_to_target_ir, prove_symbolic_mma_shape_guard

def test_symbolic_shape_guard_over_free_mnk_variables():
    gp = prove_symbolic_mma_shape_guard(16, 8, 16)
    smt_script = gp["smt2_proof_object"]["smt2_script"]
    # Verify m, n, k are genuinely free symbolic variables (no hardcoded 128)
    assert "(declare-fun m () Int)" in smt_script
    assert "(declare-fun n () Int)" in smt_script
    assert "(declare-fun k () Int)" in smt_script
    assert "128" not in smt_script
    assert gp["independent_verification"]["verdict"] == "PASS"
    if shutil.which("lean"):
        assert gp["verdict"] == "PASS"
        assert gp["lean4_certificate"]["lean4_verification"] == "LEAN4_KERNEL_TYPECHECKED_OK"
    else:
        assert gp["verdict"] == "ABSTAIN"

def test_cgc_and_stablehlo_lower_identical_graph_and_dtype():
    g = TensorGraphIR(
        graph_name="mlp_gate_silu",
        dtype="f16",
        ops=[
            GraphOpNode("matmul", ("x", "w"), "mm"),
            GraphOpNode("silu", ("mm",), "act"),
        ],
    )
    out_cgc = lower_graph_to_target_ir(g, target_format="cgc")
    out_shlo = lower_graph_to_target_ir(g, target_format="stablehlo")

    # Both exports share the exact same input graph hash, dtype, op sequence, and guard proof
    assert out_cgc["input_graph_sha256"] == out_shlo["input_graph_sha256"]
    assert out_cgc["symbolic_guard_smt2_sha256"] == out_shlo["symbolic_guard_smt2_sha256"]
    assert out_cgc["dtype"] == out_shlo["dtype"] == "f16"
    assert out_cgc["op_sequence"] == out_shlo["op_sequence"] == ["fused_matmul_silu"]
    assert "cgc_op.fused_matmul_silu" in out_cgc["ir_text"]
    assert "stablehlo.custom_call @fused_matmul_silu" in out_shlo["ir_text"]

def test_cgc_and_stablehlo_lower_fused_rmsnorm_matmul():
    g = TensorGraphIR(
        graph_name="attn_in_proj",
        dtype="bf16",
        ops=[
            GraphOpNode("rmsnorm", ("x", "gamma"), "normed"),
            GraphOpNode("matmul", ("normed", "wq"), "q"),
        ],
    )
    out_cgc = lower_graph_to_target_ir(g, target_format="cgc")
    out_shlo = lower_graph_to_target_ir(g, target_format="stablehlo")
    assert out_cgc["op_sequence"] == out_shlo["op_sequence"] == ["fused_rmsnorm_matmul"]
    assert "cgc_op.fused_rmsnorm_matmul" in out_cgc["ir_text"]
    assert "stablehlo.custom_call @fused_rmsnorm_matmul" in out_shlo["ir_text"]
