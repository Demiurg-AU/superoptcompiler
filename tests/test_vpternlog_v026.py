import ctypes
import subprocess
import numpy as np
import pytest
from frontend.multivar import parse_expression
from frontend.vpternlog import synthesize_vpternlog, prove_vpternlog
from frontend.array_compiler import build_verified_vpternlog_avx512, descriptor


def test_vpternlog_truth_table_and_z3():
    maj = parse_expression("((x & y) ^ (x & z)) ^ (y & z)", ("x", "y", "z"))
    opt, wit = synthesize_vpternlog(maj, 64)
    assert opt[0] == "vpternlog"
    assert wit[0]["imm8"] == 0xE8
    assert wit[0]["proof"] == "PASS"

    ch = parse_expression("(x & y) ^ ((x ^ -1) & z)", ("x", "y", "z"))
    opt_ch, wit_ch = synthesize_vpternlog(ch, 64)
    assert opt_ch[0] == "vpternlog"
    assert wit_ch[0]["imm8"] == 0xCA
    assert wit_ch[0]["proof"] == "PASS"

    # Negative check: Z3 must reject wrong imm8 truth table
    bad = prove_vpternlog(maj, ("var", "x"), ("var", "y"), ("var", "z"), 0xE9, 64)
    assert bad["verdict"] == "FAIL"


@pytest.mark.parametrize("n", [0, 1, 7, 8, 17, 257])
def test_vpternlog_avx512_native_execution(tmp_path, n):
    expr = "(((x ^ y) | z) ^ ((x & z) | ((y ^ -1) & x)))"
    ast = parse_expression(expr, ("x", "y", "z"))
    opt_node, wit, base_so, opt_so = build_verified_vpternlog_avx512(ast, ("x", "y", "z"), tmp_path / f"n_{n}")
    assert wit[0]["proof"] == "PASS"

    if n == 257:
        asm = subprocess.check_output(["llvm-objdump-22", "--disassemble-symbols=_mlir_ciface_kernel", str(opt_so)], text=True)
        assert "vpternlogq" in asm

    rng = np.random.default_rng(202600 + n)
    ax = rng.integers(0, 2**64, size=n, dtype=np.uint64)
    ay = rng.integers(0, 2**64, size=n, dtype=np.uint64)
    az = rng.integers(0, 2**64, size=n, dtype=np.uint64)
    ob = np.zeros(n, dtype=np.uint64)
    oo = np.zeros(n, dtype=np.uint64)

    fb = ctypes.CDLL(str(base_so))._mlir_ciface_kernel
    fo = ctypes.CDLL(str(opt_so))._mlir_ciface_kernel
    fb(ctypes.byref(descriptor(ax)), ctypes.byref(descriptor(ay)), ctypes.byref(descriptor(az)), ctypes.byref(descriptor(ob)))
    fo(ctypes.byref(descriptor(ax)), ctypes.byref(descriptor(ay)), ctypes.byref(descriptor(az)), ctypes.byref(descriptor(oo)))
    assert np.array_equal(ob, oo)
