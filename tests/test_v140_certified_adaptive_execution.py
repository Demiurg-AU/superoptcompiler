import ctypes
import json
import math
import subprocess
import sys
import numpy as np
import pytest
from frontend.certified_adaptive_sparse_attn import (
    check_argmax_preservation_runtime,
    prove_adaptive_block_sparse_and_argmax,
)
from frontend.transactional_kv_cache import (
    VerifiedTransactionalKVCache,
    prove_transactional_cow_kv_invariants,
)
from verifier.independent_smt_checker import verify_smt2_proof_independently

def test_z3_and_independent_smt2_proofs_for_cae_and_cow_kv():
    p_cae = prove_adaptive_block_sparse_and_argmax(epsilon=1e-3, v_max=1.0)
    assert p_cae["verdict"] == "PASS"
    assert p_cae["truncation_bound_2vmax_delta_le_eps"] is True
    assert p_cae["argmax_preservation_2eps_gap"] is True
    assert p_cae["independent_verification"]["verdict"] == "PASS"

    # Tampering with the SMT2 script must be caught by independent verifier
    tampered = dict(p_cae["smt2_proof_object"])
    tampered["smt2_script"] = tampered["smt2_script"] + "\n; tampered\n"
    with pytest.raises(ValueError, match="SMT2_PROOF_SHA256_MISMATCH"):
        verify_smt2_proof_independently(tampered)

    # CAE runtime argmax preservation gate
    assert check_argmax_preservation_runtime([10.0, 9.99, 1.0], epsilon=1e-3)["selected_mode"] == "CERTIFIED_ADAPTIVE_SPARSE"
    assert check_argmax_preservation_runtime([10.0, 9.999, 1.0], epsilon=1e-3)["selected_mode"] == "DENSE_FALLBACK"

    # Transactional CoW Paged KV-Cache proof + lifecycle (BEGIN -> WRITE -> FORK -> CoW WRITE -> ROLLBACK)
    p_kv = prove_transactional_cow_kv_invariants()
    assert p_kv["verdict"] == "PASS"
    assert p_kv["cow_rollback_fork_preserves_parent"] is True

    kv = VerifiedTransactionalKVCache(num_blocks=8, block_size=16)
    parent = kv.begin()
    p0 = kv.write_logical_page(parent, 0)
    p1 = kv.write_logical_page(parent, 1)
    assert kv.refcounts[p0] == 1 and kv.refcounts[p1] == 1

    # Speculative fork shares prefix pages (refcount == 2)
    child = kv.fork(parent)
    assert kv.refcounts[p0] == 2 and kv.refcounts[p1] == 2
    assert kv.read_pages(child) == [p0, p1]

    # Child writes to logical page 1 -> Copy-on-Write allocates exclusive page p1_child != p1
    p1_child = kv.write_logical_page(child, 1)
    assert p1_child != p1
    assert kv.refcounts[p1] == 1 and kv.refcounts[p1_child] == 1

    # Rollback speculative child -> frees child-only pages, parent pages remain completely intact!
    kv.rollback(child)
    assert kv.read_pages(parent) == [p0, p1]
    assert kv.refcounts[p0] == 1 and kv.refcounts[p1] == 1
    assert kv.refcounts[p1_child] == 0

def test_cli_certified_adaptive_sparse_attn_and_verify_smt2(tmp_path):
    so_path = tmp_path / "adaptive_sparse.so"
    cert_path = tmp_path / "adaptive_sparse.so.cert.json"
    p_compile = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-adaptive-sparse", "--epsilon", "1e-3", "--v-max", "1.0", "--tile-bc", "8", "--func", "cas_attn_c", "-o", str(so_path), "--cert", str(cert_path)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p_compile.stdout)["verdict"] == "PASS"

    # Independent CLI verification of exported SMT2 proof object
    p_ver = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "verify-smt2", str(cert_path)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p_ver.stdout)["verdict"] == "PASS"

    lib = ctypes.CDLL(str(so_path))
    fn = lib.cas_attn_c
    fn.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4 + [ctypes.c_int] * 3 + [ctypes.c_double, ctypes.c_double]

    BH, S, D = 2, 24, 16
    scale = 1.0 / math.sqrt(D)
    rng = np.random.default_rng(1401)
    Q = rng.uniform(-1.0, 1.0, size=(BH, S, D)).astype(np.float64)
    K = rng.uniform(-1.0, 1.0, size=(BH, S, D)).astype(np.float64)
    V = rng.uniform(-1.0, 1.0, size=(BH, S, D)).astype(np.float64)

    # Set first tile [0..8) to very high score for query row 23 and second tile [8..16) to near-zero keys so tile 1 is safely pruned
    Q[:, 23, :] = 2.0
    K[:, 0:8, :] = 2.0
    K[:, 8:16, :] = 1e-6
    V[:, 0:8, :] = 3.0
    V[:, 8:16, :] = -9.0

    O_sparse = np.zeros((BH, S, D), dtype=np.float64)
    # prune_threshold = -15.0 -> prunes tiles whose certified upper bound < m_prev - 15.0 (mass < exp(-15) ~ 3e-7)
    fn(
        Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        O_sparse.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        BH, S, D, scale, -15.0,
    )

    sc = np.matmul(Q, np.transpose(K, (0, 2, 1))) * scale
    sc = np.where(np.triu(np.ones((S, S), dtype=bool), k=1), -np.inf, sc)
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
    O_dense_ref = np.matmul(pr, V)

    np.testing.assert_allclose(O_sparse, O_dense_ref, rtol=1e-5, atol=1e-5)
