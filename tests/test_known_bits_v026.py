import subprocess
from frontend.multivar import parse_expression
from frontend.array_compiler import build_fused_avx512_pipeline
from verifier.known_bits import KnownBits, compute_known_bits, simplify_demanded_bits, prove_under_known_bits


def test_known_bits_forward_and_z3():
    upper56 = ((1 << 64) - 1) ^ 0xFF
    env = {
        "x": KnownBits(64, zeros=upper56, ones=0),
        "y": KnownBits(64, zeros=upper56 | 0x7, ones=0),
    }
    expr = parse_expression("(x & 255) + (y | 7)", ("x", "y"))
    kb = compute_known_bits(expr, env, 64)
    assert (kb.zeros >> 9) == (((1 << 55) - 1))

    src = parse_expression("(x & 255) + y", ("x", "y"))
    tgt = parse_expression("x + y", ("x", "y"))
    assert prove_under_known_bits(src, tgt, ("x", "y"), env, 64)["verdict"] == "PASS"

    bad = parse_expression("(x & 15) + y", ("x", "y"))
    res_bad = prove_under_known_bits(bad, tgt, ("x", "y"), env, 64)
    assert res_bad["verdict"] == "FAIL"
    assert (res_bad["counterexample"]["x"] & 0xF0) != 0


def test_demanded_bits_pruning():
    env = {"x": KnownBits.unknown(64), "y": KnownBits.unknown(64)}
    ast = parse_expression("(x + (y * 256)) & 255", ("x", "y"))
    pruned = simplify_demanded_bits(ast, 0xFF, env, 64)
    assert pruned == ("var", "x")
    assert prove_under_known_bits(ast, pruned, ("x", "y"), env, 64, demanded_mask=0xFF)["verdict"] == "PASS"


def test_fused_avx512_pipeline_auto_vpternlog(tmp_path):
    bp = ("x", "y", "z")
    all_v = ("x", "y", "z", "t1", "t2")
    stages = [
        ("t1", parse_expression("x & y", all_v), ("x", "y")),
        ("t2", parse_expression("x & z", all_v), ("x", "z")),
        ("out", parse_expression("(t1 ^ t2) ^ (y & z)", all_v), ("y", "z", "t1", "t2")),
    ]
    _, opt_ast, trace, proof, _, fused_so = build_fused_avx512_pipeline(stages, bp, tmp_path / "fused_tern")
    assert proof["verdict"] == "PASS"
    assert opt_ast[0] == "vpternlog"
    assert trace["vpternlog"][0]["imm8"] == 0xE8
    asm = subprocess.check_output(["llvm-objdump-22", "--disassemble-symbols=_mlir_ciface_kernel", str(fused_so)], text=True)
    assert "vpternlogq" in asm
