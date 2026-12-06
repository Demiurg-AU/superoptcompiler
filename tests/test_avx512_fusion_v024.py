import ctypes
import numpy as np
from frontend.multivar import parse_expression
from frontend.array_compiler import build_fused_avx512_pipeline, descriptor
from verifier.loop_contract import prove_partition

def test_avx512_partition_and_fused_pipeline(tmp_path):
    res = prove_partition(8, 8)
    assert all(v == "PASS" for v in res.values())

    bp = ("x", "y", "z")
    stages = [
        ("t1", parse_expression("((x^y)*z)", ("x", "y", "z")), ("x", "y", "z")),
        ("t2", parse_expression("(2*((x&y)*z))", ("x", "y", "z")), ("x", "y", "z")),
        ("t3", parse_expression("(y*z)", ("y", "z")), ("y", "z")),
        ("out", parse_expression("((t1+t2)-t3)", ("x", "y", "z", "t1", "t2", "t3")), ("t1", "t2", "t3")),
    ]
    _, opt_ast, _, proof, stage_sos, fused_so = build_fused_avx512_pipeline(stages, bp, tmp_path / "fused")
    assert proof["verdict"] == "PASS"

    rng = np.random.default_rng(777)
    for n in (0, 1, 7, 8, 9, 67, 515):
        bufs = {k: rng.integers(0, 1 << 60, size=n, dtype=np.uint64) for k in bp}
        for on, _, _ in stages:
            bufs[on] = np.zeros(n, dtype=np.uint64)
        descs = {k: descriptor(v) for k, v in bufs.items()}
        for on, sp, p in stage_sos:
            fn = ctypes.CDLL(str(p))._mlir_ciface_kernel
            fn(*([ctypes.byref(descs[x]) for x in sp] + [ctypes.byref(descs[on])]))
        of = np.zeros(n, dtype=np.uint64)
        df = descriptor(of)
        ctypes.CDLL(str(fused_so))._mlir_ciface_kernel(ctypes.byref(descs["x"]), ctypes.byref(descs["y"]), ctypes.byref(descs["z"]), ctypes.byref(df))
        assert np.array_equal(bufs["out"], of)
