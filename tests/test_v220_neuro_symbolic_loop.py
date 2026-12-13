from optimizer.neuro_symbolic_loop import evaluate_llm_compiler_candidates

def test_v220_neuro_symbolic_filters_hallucinations_and_certifies_valid_rewrites():
    res = evaluate_llm_compiler_candidates(
        spec_fn=lambda x, y: (x + y) - (x ^ y),
        candidates={
            "valid_carry_identity": lambda x, y: (x & y) * 2,
            "hallucinated_xor_only": lambda x, y: x ^ y,
        },
        bit_width=32,
    )
    assert "valid_carry_identity" in res["accepted"]
    assert res["accepted"]["valid_carry_identity"]["verdict"] == "PASS"
    assert res["accepted"]["valid_carry_identity"]["independent_verification"]["verdict"] == "PASS"
    assert "hallucinated_xor_only" in res["rejected"]
    assert res["rejected"]["hallucinated_xor_only"]["verdict"] == "REJECTED_HALLUCINATION"
