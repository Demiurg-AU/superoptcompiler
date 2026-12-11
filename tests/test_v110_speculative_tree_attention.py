import ctypes
import json
import math
import shutil
import subprocess
import sys
import numpy as np
import pytest
from frontend.speculative_tree_attention_avx512 import prove_speculative_tree_mask_symbolic, verify_concrete_tree_mask

def test_z3_speculative_tree_mask_proof_and_leak_rejection():
    p = prove_speculative_tree_mask_symbolic(max_nodes=16)
    assert p["verdict"] == "PASS"
    assert p["future_sibling_leakage_impossible"] is True
    assert p["ancestor_transitivity_proven"] is True

    parents = [-1, 0, 1, 2, 0, 4]
    mask = np.zeros((6, 6), dtype=np.uint8)
    for i in range(6):
        cur = i
        while cur != -1:
            mask[i, cur] = 1
            cur = parents[cur]
    assert verify_concrete_tree_mask(mask)["verdict"] == "PASS"

    bad_leak = mask.copy()
    bad_leak[4, 1] = 1
    with pytest.raises(ValueError, match="TREE_MASK_NOT_TRANSITIVE"):
        verify_concrete_tree_mask(bad_leak)

    bad_future = mask.copy()
    bad_future[1, 4] = 1
    with pytest.raises(ValueError, match="TREE_MASK_FUTURE_OR_SIBLING_LEAK"):
        verify_concrete_tree_mask(bad_future)

def test_cli_speculative_tree_attention_matches_sequential_branches_and_rust_ffi(tmp_path):
    so_path = tmp_path / "tree_attn.so"
    crate_dir = tmp_path / "rust_tree"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-tree-attn", "--max-tree-nodes", "64", "--func", "tree_attn_c", "-o", str(so_path), "--rust-crate-dir", str(crate_dir)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(proc.stdout)["rust_crate"]["verdict"] == "PASS"

    lib = ctypes.CDLL(str(so_path))
    fn = lib.tree_attn_c
    fn.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double)] + [ctypes.c_int] * 3 + [ctypes.c_double]

    parents = [-1, 0, 1, 2, 0, 4]
    S, BH, D = 6, 3, 21
    mask = np.zeros((S, S), dtype=np.uint8)
    for i in range(S):
        cur = i
        while cur != -1:
            mask[i, cur] = 1
            cur = parents[cur]
    verify_concrete_tree_mask(mask)

    rng = np.random.default_rng(1101)
    scale = 1.0 / math.sqrt(D)
    Q = rng.uniform(-3.0, 3.0, size=(BH, S, D)).astype(np.float64)
    K = rng.uniform(-3.0, 3.0, size=(BH, S, D)).astype(np.float64)
    V = rng.uniform(-2.0, 2.0, size=(BH, S, D)).astype(np.float64)
    O_tree = np.zeros((BH, S, D), dtype=np.float64)

    fn(
        Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        O_tree.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        BH, S, D, scale,
    )

    def seq_causal_attn(qb, kb, vb):
        sb = qb.shape[1]
        sc = np.matmul(qb, np.transpose(kb, (0, 2, 1))) * scale
        sc = np.where(np.triu(np.ones((sb, sb), dtype=bool), k=1), -np.inf, sc)
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
        return np.matmul(pr, vb)

    branch_a = [0, 1, 2, 3]
    branch_b = [0, 4, 5]
    out_a = seq_causal_attn(Q[:, branch_a, :], K[:, branch_a, :], V[:, branch_a, :])
    out_b = seq_causal_attn(Q[:, branch_b, :], K[:, branch_b, :], V[:, branch_b, :])
    np.testing.assert_allclose(O_tree[:, branch_a, :], out_a, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(O_tree[:, branch_b, :], out_b, rtol=1e-11, atol=1e-11)

    if shutil.which("cargo"):
        lib_rs = crate_dir / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_tree_attn_and_leak_guard() {\n"
            + "        let q = vec![1.0f64; 1 * 2 * 8];\n"
            + "        let k = vec![0.5f64; 1 * 2 * 8];\n"
            + "        let v = vec![7.0f64; 1 * 2 * 8];\n"
            + "        let mut o = vec![0.0f64; 1 * 2 * 8];\n"
            + "        let valid_mask = vec![1u8, 0u8, 1u8, 1u8];\n"
            + "        invoke_verified(&q, &k, &v, &valid_mask, &mut o, 1, 2, 8, 0.25).unwrap();\n"
            + "        assert!((o[0] - 7.0).abs() < 1e-12);\n"
            + "        let bad_leak = vec![1u8, 1u8, 1u8, 1u8];\n"
            + "        assert_eq!(invoke_verified(&q, &k, &v, &bad_leak, &mut o, 1, 2, 8, 0.25).unwrap_err(), \"TREE_MASK_FUTURE_LEAK\");\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(crate_dir), check=True, capture_output=True, text=True)
