import shutil
from backend.cgc_mlir_exporter import GraphOpNode, TensorGraphIR, lower_graph_to_target_ir, prove_symbolic_mma_shape_guard

def test_symbolic_shape_guard_over_free_mnk_variables():
    gp = prove_symbolic_mma_shape_guard(16, 8, 16)
    smt_script = gp["smt2_proof_object"]["smt2_script"]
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

    assert out_cgc["input_graph_sha256"] == out_shlo["input_graph_sha256"]
    assert out_cgc["symbolic_guard_smt2_sha256"] == out_shlo["symbolic_guard_smt2_sha256"]
    assert out_cgc["dtype"] == out_shlo["dtype"] == "f16"
    assert out_cgc["op_sequence"] == out_shlo["op_sequence"] == ["fused_matmul_silu"]
    assert "cgc_op.matmul" in out_cgc["ir_text"] and "cgc_op.silu" in out_cgc["ir_text"]
    assert "stablehlo.custom_call @fused_matmul_silu" in out_shlo["ir_text"]

def test_multi_op_chain_fusion_rmsnorm_matmul_silu_and_add():
    g = TensorGraphIR(
        graph_name="rmsnorm_matmul_silu_res",
        dtype="bf16",
        ops=[
            GraphOpNode("rmsnorm", ("x", "gamma"), "rn"),
            GraphOpNode("matmul", ("rn", "w"), "mm"),
            GraphOpNode("silu", ("mm",), "act"),
            GraphOpNode("add", ("act", "bias"), "out"),
        ],
    )
    out_cgc = lower_graph_to_target_ir(g, target_format="cgc")
    out_shlo = lower_graph_to_target_ir(g, target_format="stablehlo")
    assert out_cgc["op_sequence"] == out_shlo["op_sequence"] == ["fused_rmsnorm_matmul", "silu", "add"]
    assert "cgc_op.rmsnorm" in out_cgc["ir_text"] and "cgc_op.matmul" in out_cgc["ir_text"]
    assert "stablehlo.custom_call @fused_rmsnorm_matmul" in out_shlo["ir_text"]
