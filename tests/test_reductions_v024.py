import ctypes
import numpy as np
from frontend.multivar import parse_expression
from frontend.array_compiler import prove_reduction_associativity, build_verified_reduction_pair, descriptor

def test_verified_reductions_and_tails(tmp_path):
    for op in ("add", "xor", "and", "or"):
        res = prove_reduction_associativity(op, 64)
        assert all(v == "PASS" for v in res.values())

    bp = ("x", "y", "z")
    src = parse_expression("(((x^y)*z)+(2*((x&y)*z)))-(y*z)", bp)
    _, _, proofs, base_so, opt_so = build_verified_reduction_pair(src, bp, "add", tmp_path / "red")
    assert proofs["body_equivalence"]["verdict"] == "PASS"

    fnb = ctypes.CDLL(str(base_so))._mlir_ciface_kernel
    fno = ctypes.CDLL(str(opt_so))._mlir_ciface_kernel
    fnb.restype = ctypes.c_uint64
    fno.restype = ctypes.c_uint64

    rng = np.random.default_rng(999)
    for n in (0, 1, 7, 8, 9, 67, 515):
        ax = rng.integers(0, 2 ** 60, size=n, dtype=np.uint64)
        ay = rng.integers(0, 2 ** 60, size=n, dtype=np.uint64)
        az = rng.integers(0, 2 ** 60, size=n, dtype=np.uint64)
        assert fnb(ctypes.byref(descriptor(ax)), ctypes.byref(descriptor(ay)), ctypes.byref(descriptor(az))) == fno(ctypes.byref(descriptor(ax)), ctypes.byref(descriptor(ay)), ctypes.byref(descriptor(az)))
