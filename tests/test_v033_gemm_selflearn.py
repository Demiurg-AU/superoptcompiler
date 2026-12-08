import ctypes
import json
import subprocess
import sys
import numpy as np

from frontend.c_extractor import detect_c_gemm_2d
from frontend.gemm_avx512 import (
    MemRef2D,
    build_verified_generalized_gemm_avx512,
    descriptor2d,
    prove_generalized_gemm,
)
from optimizer.self_learning import SelfLearningExperienceStore, learn_best_gemm_tiling


def test_z3_generalized_gemm_proof():
    proof = prove_generalized_gemm(mc=64, kc=64, nc=64, mr=4, nr=16, width=64)
    assert proof["verdict"] == "PASS"
    assert proof["generalized_gemm"] is True
    assert proof["formula"] == "C = alpha * (A * B) + beta * C"


def test_generalized_gemm_avx512_execution_with_tails(tmp_path):
    # Non-multiple of 4x16 (e.g. 37x53x29) to exercise both AVX-512 main loop and scalar tails
    M, N, K = 37, 53, 29
    alpha, beta = 5, 3
    proof, so_path = build_verified_generalized_gemm_avx512(tmp_path, mc=32, kc=32, nc=32, mr=4, nr=16)
    assert proof["verdict"] == "PASS"

    rng = np.random.default_rng(42)
    A = rng.integers(0, 20, size=(M, K), dtype=np.uint64)
    B = rng.integers(0, 20, size=(K, N), dtype=np.uint64)
    C_init = rng.integers(0, 20, size=(M, N), dtype=np.uint64)
    C_out = C_init.copy()

    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_gemm_kernel
    fn.argtypes = [
        ctypes.POINTER(MemRef2D),
        ctypes.POINTER(MemRef2D),
        ctypes.POINTER(MemRef2D),
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    fn.restype = None

    mA, mB, mC = descriptor2d(A), descriptor2d(B), descriptor2d(C_out)
    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), alpha, beta)

    expected = np.uint64(alpha) * (A @ B) + np.uint64(beta) * C_init
    np.testing.assert_array_equal(C_out, expected)


def test_detect_c_gemm_2d_generalized_variants():
    c_variant_a = """
    void gemm_a(const uint64_t *A, const uint64_t *B, uint64_t *C, uint64_t M, uint64_t N, uint64_t K, uint64_t a, uint64_t b) {
        for (uint64_t i = 0; i < M; ++i) {
            for (uint64_t j = 0; j < N; ++j) {
                uint64_t sum = 0;
                for (uint64_t k = 0; k < K; ++k) {
                    sum += A[i * K + k] * B[k * N + j];
                }
                C[i * N + j] = a * sum + b * C[i * N + j];
            }
        }
    }
    """
    det_a = detect_c_gemm_2d(c_variant_a, "gemm_a")
    assert det_a is not None
    assert det_a["pattern"] == "2D_GEMM_GENERALIZED_ALPHA_BETA_AVX512"
    assert det_a["generalized"] is True
    assert det_a["scalars"] == ["a", "b"]

    c_variant_b = """
    void gemm_b(const uint64_t *A, const uint64_t *B, uint64_t *C, uint64_t M, uint64_t N, uint64_t K, uint64_t alpha, uint64_t beta) {
        for (uint64_t i = 0; i < M; ++i) {
            for (uint64_t j = 0; j < N; ++j) {
                uint64_t acc = 0;
                for (uint64_t k = 0; k < K; ++k) {
                    acc += A[i * K + k] * B[k * N + j];
                }
                C[i * N + j] = beta * C[i * N + j] + alpha * acc;
            }
        }
    }
    """
    det_b = detect_c_gemm_2d(c_variant_b, "gemm_b")
    assert det_b is not None
    assert det_b["generalized"] is True
    assert det_b["scalars"] == ["alpha", "beta"]


def test_k3_self_learning_store_and_cli(tmp_path):
    store_file = tmp_path / "k3_exp.jsonl"
    res = learn_best_gemm_tiling(
        M=64,
        N=64,
        K=64,
        generalized=True,
        store_path=store_file,
        candidates=[(32, 32, 32), (64, 64, 64)],
    )
    assert res["verdict"] == "PASS"
    assert res["candidates_evaluated"] == 2
    assert res["selected_policy"]["z3_verdict"] == "PASS"

    store = SelfLearningExperienceStore(store_file)
    entries = store.load_all()
    assert len(entries) == 2
    assert all("entry_sha256" in e for e in entries)

    # Verify CLI invocation
    cli_store = tmp_path / "cli_exp.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "runtime.cli",
            "self-learn",
            "--M",
            "64",
            "--N",
            "64",
            "--K",
            "64",
            "--store",
            str(cli_store),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["verdict"] == "PASS"
    assert cli_store.is_file()
