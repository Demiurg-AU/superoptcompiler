import ctypes
import json
import math
import shutil
import subprocess
import sys
import numpy as np
import pytest
from frontend.paged_kv_attention_avx512 import prove_paged_kv_isolation_invariants, verify_concrete_block_tables

def test_z3_paged_kv_isolation_and_collision_rejection():
    p = prove_paged_kv_isolation_invariants(block_size=16)
    assert p["verdict"] == "PASS"
    assert p["cross_request_page_isolation_proven"] is True
    assert p["page_offset_in_bounds"] is True
    assert p["gqa_head_mapping_safe"] is True

    # Valid disjoint physical pages for 2 users (BlockSize=16: req0 needs 2 blocks, req1 needs 3 blocks)
    bt = np.array([[7, 2, -1, -1], [5, 0, 9, -1]], dtype=np.int32)
    cl = np.array([25, 37], dtype=np.int32)
    assert verify_concrete_block_tables(bt, cl, num_blocks=12, block_size=16)["verified_active_pages"] == 5

    # Reject cross-request page collision (user 1 tries to map user 0's physical page 7!)
    bt_collide = np.array([[7, 2, -1, -1], [5, 7, 9, -1]], dtype=np.int32)
    with pytest.raises(ValueError, match="CROSS_REQUEST_PAGE_COLLISION_DETECTED"):
        verify_concrete_block_tables(bt_collide, cl, num_blocks=12, block_size=16)

    # Reject out-of-bounds physical page
    bt_oob = np.array([[7, 12, -1, -1], [5, 0, 9, -1]], dtype=np.int32)
    with pytest.raises(ValueError, match="PHYSICAL_BLOCK_OUT_OF_BOUNDS"):
        verify_concrete_block_tables(bt_oob, cl, num_blocks=12, block_size=16)

def test_cli_paged_kv_gqa_decode_attention_and_rust_ffi(tmp_path):
    so_path = tmp_path / "paged_kv.so"
    crate_dir = tmp_path / "rust_pkv"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-paged-kv", "--block-size", "8", "--func", "pkv_attn_c", "-o", str(so_path), "--rust-crate-dir", str(crate_dir)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(proc.stdout)["rust_crate"]["verdict"] == "PASS"

    lib = ctypes.CDLL(str(so_path))
    fn = lib.pkv_attn_c
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ] + [ctypes.c_int] * 7 + [ctypes.c_double]

    B, Hq, Hkv, NumBlocks, BlockSize, MaxBlocks, D = 2, 6, 2, 10, 8, 4, 19
    scale = 1.0 / math.sqrt(D)
    rng = np.random.default_rng(1301)

    Q = rng.uniform(-3.0, 3.0, size=(B, Hq, D)).astype(np.float64)
    K_cache = rng.uniform(-3.0, 3.0, size=(NumBlocks, Hkv, BlockSize, D)).astype(np.float64)
    V_cache = rng.uniform(-2.0, 2.0, size=(NumBlocks, Hkv, BlockSize, D)).astype(np.float64)
    # Non-contiguous fragmented physical blocks for 2 independent users
    BlockTables = np.array([[6, 1, 8, -1], [3, 9, 0, 4]], dtype=np.int32)
    ContextLens = np.array([19, 27], dtype=np.int32)  # 19 tokens (3 blocks), 27 tokens (4 blocks)
    verify_concrete_block_tables(BlockTables, ContextLens, NumBlocks, BlockSize)
    O = np.zeros((B, Hq, D), dtype=np.float64)

    fn(
        Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        K_cache.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_cache.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        BlockTables.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ContextLens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        O.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B, Hq, Hkv, NumBlocks, BlockSize, MaxBlocks, D, scale,
    )

    # Reconstruct contiguous KV per user and verify against exact GQA Softmax
    G = Hq // Hkv
    for b in range(B):
        clen = int(ContextLens[b])
        k_seq = np.zeros((Hkv, clen, D), dtype=np.float64)
        v_seq = np.zeros((Hkv, clen, D), dtype=np.float64)
        for t in range(clen):
            pb = BlockTables[b, t // BlockSize]
            off = t % BlockSize
            k_seq[:, t, :] = K_cache[pb, :, off, :]
            v_seq[:, t, :] = V_cache[pb, :, off, :]
        k_rep = np.repeat(k_seq, G, axis=0)
        v_rep = np.repeat(v_seq, G, axis=0)
        sc = np.einsum("hd,htd->ht", Q[b], k_rep) * scale
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
        exp_b = np.einsum("ht,htd->hd", pr, v_rep)
        np.testing.assert_allclose(O[b], exp_b, rtol=1e-11, atol=1e-11)

    if shutil.which("cargo"):
        lib_rs = crate_dir / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_paged_kv_and_isolation_guard() {\n"
            + "        let q = vec![1.0f64; 2 * 2 * 8];\n"
            + "        let kc = vec![0.5f64; 4 * 1 * 4 * 8];\n"
            + "        let vc = vec![5.0f64; 4 * 1 * 4 * 8];\n"
            + "        let bt_ok = vec![2i32, 0i32, 3i32, 1i32];\n"
            + "        let cl = vec![5i32, 6i32];\n"
            + "        let mut o = vec![0.0f64; 2 * 2 * 8];\n"
            + "        invoke_verified(&q, &kc, &vc, &bt_ok, &cl, &mut o, 2, 2, 1, 4, 4, 2, 8, 0.25).unwrap();\n"
            + "        assert!((o[0] - 5.0).abs() < 1e-12);\n"
            + "        let bt_collide = vec![2i32, 0i32, 2i32, 1i32];\n"
            + "        assert_eq!(invoke_verified(&q, &kc, &vc, &bt_collide, &cl, &mut o, 2, 2, 1, 4, 4, 2, 8, 0.25).unwrap_err(), \"CROSS_REQUEST_PAGE_COLLISION\");\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(crate_dir), check=True, capture_output=True, text=True)
