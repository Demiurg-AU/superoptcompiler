import ctypes
import json
import math
import subprocess
import sys
import numpy as np
from frontend.batch_invariant_reduction import prove_batch_invariance_tree_isomorphism
from frontend.mla_absorption_avx512 import prove_mla_weight_absorption

def test_z3_and_smt2_proofs_for_mla_and_batch_invariance():
    p_mla = prove_mla_weight_absorption()
    assert p_mla["verdict"] == "PASS"
    assert p_mla["bilinear_absorption_exact"] is True
    assert p_mla["independent_verification"]["verdict"] == "PASS"

    p_bi = prove_batch_invariance_tree_isomorphism()
    assert p_bi["verdict"] == "PASS"
    assert p_bi["bitwise_ieee754_reproducible"] is True
    assert p_bi["independent_verification"]["verdict"] == "PASS"

def test_cli_mla_absorption_and_bitwise_batch_invariance(tmp_path):
    mla_so = tmp_path / "mla.so"
    mla_cert = tmp_path / "mla.so.cert.json"
    subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-mla", "--func", "mla_c", "-o", str(mla_so), "--cert", str(mla_cert)],
        check=True, capture_output=True, text=True,
    )
    p_ver = subprocess.run([sys.executable, "-m", "runtime.cli", "verify-smt2", str(mla_cert)], check=True, capture_output=True, text=True)
    assert json.loads(p_ver.stdout)["verdict"] == "PASS"

    fn_mla = ctypes.CDLL(str(mla_so)).mla_c
    fn_mla.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 4 + [ctypes.c_double]

    BH, S, Dc, Dh, Dv = 3, 15, 12, 24, 19
    scale = 1.0 / math.sqrt(Dh)
    rng = np.random.default_rng(1501)
    Q = rng.uniform(-1.5, 1.5, size=(BH, S, Dh)).astype(np.float64)
    C_kv = rng.uniform(-1.5, 1.5, size=(S, Dc)).astype(np.float64)
    W_uk = rng.uniform(-0.5, 0.5, size=(BH, Dc, Dh)).astype(np.float64)
    V = rng.uniform(-1.5, 1.5, size=(BH, S, Dv)).astype(np.float64)

    Q_abs = np.ascontiguousarray(np.einsum("bsd,bcd->bsc", Q, W_uk))
    O_abs = np.zeros((BH, S, Dv), dtype=np.float64)
    fn_mla(
        Q_abs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        C_kv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        O_abs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        BH, S, Dc, Dv, scale,
    )

    K_full = np.einsum("sc,bcd->bsd", C_kv, W_uk)
    sc = np.matmul(Q, np.transpose(K_full, (0, 2, 1))) * scale
    sc = np.where(np.triu(np.ones((S, S), dtype=bool), k=1), -np.inf, sc)
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
    O_ref = np.matmul(pr, V)
    np.testing.assert_allclose(O_abs, O_ref, rtol=1e-11, atol=1e-11)

    bi_so = tmp_path / "batch_inv.so"
    subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-batch-invariant", "--func", "binv_c", "-o", str(bi_so)],
        check=True, capture_output=True, text=True,
    )
    fn_bi = ctypes.CDLL(str(bi_so)).binv_c
    fn_bi.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]

    B, D = 17, 137
    X_batch = rng.standard_normal((B, D)).astype(np.float64)
    Y_batch = np.zeros((B,), dtype=np.float64)
    fn_bi(X_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Y_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), B, D)

    for b in range(B):
        x_single = np.ascontiguousarray(X_batch[b : b + 1])
        y_single = np.zeros((1,), dtype=np.float64)
        fn_bi(x_single.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), y_single.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1, D)
        assert int(y_single.view(np.uint64)[0]) == int(Y_batch.view(np.uint64)[b])
