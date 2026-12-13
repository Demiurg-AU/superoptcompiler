import pytest
from optimizer.cse_ilp_extractor import EGraphSpec, ENode, extract_optimal_egraph_ilp

def test_tensat_eclass_ilp_chooses_cheaper_fused_alternative_and_shares_cse():
    # E-Graph with genuine alternatives inside e-classes + shared subexpression (e_norm)
    # e_norm: input normalization (cost 10), shared by both gate and up branches
    # e_gate: either unfused (matmul 30 -> silu 15 = 45) OR fused_matmul_silu (base 40 -> fused 20)
    # e_up: matmul(e_norm) (cost 25)
    eg = EGraphSpec(
        enodes=[
            ENode("n_norm", "e_norm", "rmsnorm", (), base_cost=10),
            ENode("n_gate_mm", "e_gate_mm", "matmul", ("e_norm",), base_cost=30),
            ENode("n_gate_unfused", "e_gate", "silu", ("e_gate_mm",), base_cost=15),
            ENode("n_gate_fused", "e_gate", "fused_matmul_silu", ("e_norm",), base_cost=40),
            ENode("n_up", "e_up", "matmul", ("e_norm",), base_cost=25),
        ],
        root_eclasses=["e_gate", "e_up"],
    )
    res = extract_optimal_egraph_ilp(eg)
    assert res["verdict"] == "PASS"
    assert "n_gate_fused" in res["selected_enodes"]
    assert "n_gate_unfused" not in res["selected_enodes"]
    assert "n_gate_mm" not in res["selected_enodes"]
    # e_norm (10) paid once across both e_gate and e_up + fused gate (20) + up (25) = 55
    assert res["optimal_cse_cost"] == 55

def test_tensat_eclass_ilp_rejects_cyclic_rewrite_loops():
    # e_a can be derived from e_b (cost 1) and e_b from e_a (cost 1), plus acyclic leaf cost 10
    # Solver must pick the acyclic leaf (cost 10) and forbid the 0-leaf cycle e_a <-> e_b
    eg = EGraphSpec(
        enodes=[
            ENode("n_a_from_b", "e_a", "id_cycle", ("e_b",), base_cost=1),
            ENode("n_b_from_a", "e_b", "id_cycle", ("e_a",), base_cost=1),
            ENode("n_a_leaf", "e_a", "const_tensor", (), base_cost=10),
        ],
        root_eclasses=["e_a"],
    )
    res = extract_optimal_egraph_ilp(eg)
    assert res["selected_enodes"] == ["n_a_leaf"]
    assert res["optimal_cse_cost"] == 10

def test_tensat_eclass_ilp_unsat_on_pure_cycle():
    eg = EGraphSpec(
        enodes=[
            ENode("n_a", "e_a", "loop", ("e_b",), base_cost=1),
            ENode("n_b", "e_b", "loop", ("e_a",), base_cost=1),
        ],
        root_eclasses=["e_a"],
    )
    with pytest.raises(RuntimeError, match="EGRAPH_ILP_EXTRACTION_UNSAT"):
        extract_optimal_egraph_ilp(eg)


def test_rust_egg_saturation_to_z3_ilp_cse_bridge():
    import pathlib, shutil
    from optimizer.cse_ilp_extractor import saturate_rust_and_extract_ilp
    if not pathlib.Path("engine/egraph/target/release/superopt-egraph").exists() and not shutil.which("cargo"):
        pytest.skip("Rust egraph binary and cargo unavailable")
    # MBA identity: (+ (^ x y) (* 2 (& x y))) saturates in Rust egg to (+ x y) and many variants;
    # Z3 ILP extractor must pick the minimal CSE cost (+ x y) of cost 2 instead of cost 2+6+1=9.
    res = saturate_rust_and_extract_ilp("(+ (^ x y) (* 2 (& x y)))")
    assert res["verdict"] == "PASS"
    assert res["egraph_total_enodes"] >= 5
    assert res["optimal_cse_cost"] == 2
    assert res["extracted_expr"] in ("(+ x y)", "(+ y x)")
