import ctypes
import numpy as np
from frontend.gemm_avx512 import (
    MemRef2D,
    descriptor2d,
    prove_cache_blocked_gemm,
    emit_cache_blocked_gemm_avx512,
    build_verified_cache_blocked_gemm_avx512,
)

def test_cache_blocked_gemm_proof_and_prefetch_mlir():
    proof = prove_cache_blocked_gemm(mc=64, kc=64, nc=64, mr=4, nr=16, width=64)
    assert proof["verdict"] == "PASS"
    assert proof["prefetch_enabled"] is True
    mlir = emit_cache_blocked_gemm_avx512(mc=64, kc=64, nc=64, mr=4, nr=16)
    assert "memref.prefetch" in mlir
    assert "locality<3>" in mlir

def test_cache_blocked_gemm_execution_with_tails(tmp_path):
    proof, so_path = build_verified_cache_blocked_gemm_avx512(tmp_path / "cb_gemm", mc=64, kc=64, nc=64, mr=4, nr=16)
    assert proof["verdict"] == "PASS"
    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_gemm_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3
    fn.restype = None

    rng = np.random.default_rng(130)
    A = rng.integers(0, 40, size=(130, 130), dtype=np.uint64)
    B = rng.integers(0, 40, size=(130, 130), dtype=np.uint64)
    C = np.zeros((130, 130), dtype=np.uint64)
    fn(ctypes.byref(descriptor2d(A)), ctypes.byref(descriptor2d(B)), ctypes.byref(descriptor2d(C)))
    np.testing.assert_array_equal(C, A @ B)

def test_cli_optimize_gemm_cache_tile(tmp_path):
    import json, subprocess, sys
    so_path = tmp_path / "gemm_cb.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-gemm", "--cache-tile", "--mc", "64", "--kc", "64", "--nc", "64", "-o", str(so_path)],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["verdict"] == "PASS"
    assert payload["z3_proof"]["prefetch_enabled"] is True
    assert payload["z3_proof"]["cache_tile_mc"] == 64
    assert payload["hardware_mca"]["verdict"] == "PASS"
