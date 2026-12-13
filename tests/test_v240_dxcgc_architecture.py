import shutil
import json
import subprocess
import sys
from backend.cgc_mlir_exporter import export_verified_graph_ir
from optimizer.cse_ilp_extractor import extract_optimal_dag_with_cse, plan_contention_aware_buffers

def test_v240_cgc_stablehlo_ilp_cse_and_contention_aware_memory(tmp_path):
    cgc_out = tmp_path / "model.cgc.mlir"
    res_cgc = export_verified_graph_ir("cgc", m=128, n=128, k=128, out_path=cgc_out)
    assert res_cgc["proof"]["execution_path"] == "HARDWARE_MMA_TENSOR_CORE_ALIGNED"
    if shutil.which("lean"):
        assert res_cgc["verdict"] == "PASS"
        assert res_cgc["proof"]["lean4_certificate"]["lean4_verification"] == "LEAN4_KERNEL_TYPECHECKED_OK"
    else:
        assert res_cgc["verdict"] == "ABSTAIN"
    assert "cgc.partition" in cgc_out.read_text()

    res_tail = export_verified_graph_ir("stablehlo", m=130, n=64, k=32)
    assert res_tail["proof"]["execution_path"] == "SAFE_TAIL_PEELING_DENSE_FALLBACK"
    assert "stablehlo.dot_general" in res_tail["ir_text"]

    dag = {
        "norm_x": {"op": "rmsnorm", "cost": 10, "deps": []},
        "gate": {"op": "fused_matmul_silu", "cost": 40, "deps": ["norm_x"]},
        "up": {"op": "matmul", "cost": 30, "deps": ["norm_x"]},
    }
    ilp = extract_optimal_dag_with_cse(dag, root_outputs=["gate", "up"])
    assert ilp["verdict"] == "PASS"
    assert ilp["optimal_cse_cost"] == 10 + 20 + 30
    assert ilp["hardware_fusion_applied"] is True

    mem_par = plan_contention_aware_buffers(4096, 4096, memory_limit_bytes=16384)
    assert mem_par["allocation_mode"] == "PARALLEL_CONTENTION_FREE"
    assert mem_par["independent_verification"]["verdict"] == "PASS"

    mem_ser = plan_contention_aware_buffers(4096, 4096, memory_limit_bytes=6000)
    assert mem_ser["allocation_mode"] == "SERIALIZED_MEMORY_CONSTRAINED_0ULP_SAFE"

    p_cli = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "export-cgc", "--format", "cgc", "--m", "64", "--n", "64", "--k", "64", "-o", str(tmp_path / "cli.cgc.mlir")],
        check=True, capture_output=True, text=True,
    )
    expected_v = "PASS" if shutil.which("lean") else "ABSTAIN"
    assert json.loads(p_cli.stdout)["verdict"] == expected_v
