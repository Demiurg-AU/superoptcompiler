import ctypes
import subprocess
import numpy as np
import pytest
from frontend.multivar import parse_expression
from frontend.predication import make_cmp, make_select, optimize_predicated, prove_predicated
from frontend.array_compiler import build_verified_predicated_avx512, descriptor

def test_predicated_z3_proof_and_branch_optimization():
    # True branch contains an MBA expression that collapses to (x * z)
    t_branch = parse_expression("(((x ^ y) * z) + (2 * ((x & y) * z))) - (y * z)", ("x", "y", "z"))
    f_branch = parse_expression("(y ^ z) + 1", ("x", "y", "z"))
    expr = make_select(make_cmp("ult", ("var", "x"), ("var", "y")), t_branch, f_branch)

    opt, proof = optimize_predicated(expr, ("x", "y", "z"), 64)
    assert proof["verdict"] == "PASS"
    assert opt[2] == ("mul", ("var", "x"), ("var", "z"))

    # Tautological condition (x == x) must eliminate dead false branch completely
    taut = make_select(make_cmp("eq", ("var", "x"), ("var", "x")), ("var", "y"), ("var", "z"))
    opt_taut, proof_taut = optimize_predicated(taut, ("x", "y", "z"), 64)
    assert proof_taut["verdict"] == "PASS"
    assert opt_taut == ("var", "y")

    # Unsound rewrite must fail Z3 with counterexample
    bad = make_select(make_cmp("ugt", ("var", "x"), ("var", "y")), ("mul", ("var", "x"), ("var", "z")), f_branch)
    res_bad = prove_predicated(expr, bad, ("x", "y", "z"), 64)
    assert res_bad["verdict"] == "FAIL"

@pytest.mark.parametrize("n", [0, 1, 7, 8, 17, 257])
def test_predicated_avx512_native_execution(tmp_path, n):
    t_branch = parse_expression("(x * z) + 7", ("x", "y", "z"))
    f_branch = parse_expression("(y ^ z) - 3", ("x", "y", "z"))
    expr = make_select(make_cmp("ult", ("var", "x"), ("var", "y")), t_branch, f_branch)

    opt, proof, so_path = build_verified_predicated_avx512(expr, ("x", "y", "z"), tmp_path / f"pred_{n}")
    assert proof["verdict"] == "PASS"

    if n == 257:
        asm = subprocess.check_output(["llvm-objdump-22", "--disassemble-symbols=_mlir_ciface_kernel", str(so_path)], text=True)
        assert "vpcmp" in asm and "cmov" in asm
        assert "{%k" in asm

    rng = np.random.default_rng(202700 + n)
    ax = rng.integers(0, 2**60, size=n, dtype=np.uint64)
    ay = rng.integers(0, 2**60, size=n, dtype=np.uint64)
    az = rng.integers(0, 2**60, size=n, dtype=np.uint64)
    out = np.zeros(n, dtype=np.uint64)

    fn = ctypes.CDLL(str(so_path))._mlir_ciface_kernel
    fn(ctypes.byref(descriptor(ax)), ctypes.byref(descriptor(ay)), ctypes.byref(descriptor(az)), ctypes.byref(descriptor(out)))
    expected = np.where(ax < ay, (ax * az) + np.uint64(7), (ay ^ az) - np.uint64(3))
    assert np.array_equal(out, expected)
