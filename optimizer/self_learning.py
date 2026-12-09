"""K3 Local Self-Learning Optimizer: Z3-gated tile & pass policy learner with llvm-mca-22 + CLOCK_MONOTONIC_RAW feedback."""
import ctypes
import hashlib
import json
import pathlib
import statistics
import tempfile
import time
import numpy as np
from frontend.gemm_avx512 import (
    MemRef2D,
    descriptor2d,
    build_verified_cache_blocked_gemm_avx512,
    build_verified_generalized_gemm_avx512,
)
from runtime.mca import analyze_so_mca

DEFAULT_TILE_CANDIDATES = [
    (32, 32, 32),
    (64, 64, 64),
    (64, 128, 64),
    (128, 64, 128),
]

class SelfLearningExperienceStore:
    """Append-only JSONL experience journal recording verified configurations and hardware rewards."""

    def __init__(self, store_path):
        self.path = pathlib.Path(store_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> list[dict]:
        if not self.path.is_file():
            return []
        entries = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def best_recipe(self, task_key: str) -> dict | None:
        matches = [e for e in self.load_all() if e.get("task_key") == task_key and e.get("z3_verdict") == "PASS"]
        if not matches:
            return None
        return max(matches, key=lambda e: e.get("reward_score", 0.0))

    def record(self, entry: dict) -> dict:
        payload = json.dumps(entry, sort_keys=True)
        entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        stamped = {**entry, "entry_sha256": entry_hash}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(stamped, sort_keys=True) + "\n")
        return stamped

def learn_best_gemm_tiling(
    M: int = 128,
    N: int = 128,
    K: int = 128,
    generalized: bool = False,
    store_path: str | pathlib.Path = "/home/adminwslconfig/SUPEROPT_SAVED_WORK/LATEST/self_learning_experience.jsonl",
    candidates: list[tuple[int, int, int]] | None = None,
    mirror_target: str | pathlib.Path | None = None,
) -> dict:
    """Explore cache-tile candidates (Mc, Kc, Nc), gate every candidate with Z3, measure CLOCK_MONOTONIC_RAW + llvm-mca-22, and persist the winning policy."""
    store = SelfLearningExperienceStore(store_path)
    task_key = f"gemm_{'gen_' if generalized else ''}{M}x{N}x{K}"
    pool = candidates or DEFAULT_TILE_CANDIDATES
    rng = np.random.default_rng(M + N + K)
    A = rng.integers(0, 32, size=(M, K), dtype=np.uint64)
    B = rng.integers(0, 32, size=(K, N), dtype=np.uint64)
    C_init = rng.integers(0, 32, size=(M, N), dtype=np.uint64)
    alpha, beta = 3, 2
    expected = (alpha * (A @ B) + beta * C_init) if generalized else (A @ B)
    evaluated = []
    for mc, kc, nc in pool:
        if mc > M or nc > N:
            continue
        with tempfile.TemporaryDirectory(prefix="superopt-k3-learn-") as td:
            if generalized:
                proof, so_path = build_verified_generalized_gemm_avx512(td, mc=mc, kc=kc, nc=nc, mr=4, nr=16)
            else:
                proof, so_path = build_verified_cache_blocked_gemm_avx512(td, mc=mc, kc=kc, nc=nc, mr=4, nr=16)
            if proof.get("verdict") != "PASS":
                continue
            mca = analyze_so_mca(so_path)
            lib = ctypes.CDLL(str(so_path))
            fn = lib._mlir_ciface_gemm_kernel
            if generalized:
                fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.c_int64, ctypes.c_int64]
            else:
                fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
            fn.restype = None
            C_buf = C_init.copy() if generalized else np.zeros((M, N), dtype=np.uint64)
            mA, mB, mC = descriptor2d(A), descriptor2d(B), descriptor2d(C_buf)
            # Warmup + semantic oracle check
            if generalized:
                fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), alpha, beta)
            else:
                fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC))
            np.testing.assert_array_equal(C_buf, expected)
            samples_ns = []
            for _ in range(7):
                if generalized:
                    np.copyto(C_buf, C_init)
                    t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), alpha, beta)
                    t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                else:
                    C_buf.fill(0)
                    t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                    fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC))
                    t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                samples_ns.append(max(t1 - t0, 1))
            med_ns = int(statistics.median(samples_ns))
            ipc = float(mca.get("ipc") or 1.0)
            # Reward combines throughput speed (1e9 / ns) and hardware pipeline IPC
            reward = round((1e9 / med_ns) * (1.0 + 0.1 * ipc), 4)
            rec = store.record({
                "task_key": task_key,
                "generalized": generalized,
                "shape": [M, N, K],
                "tile": [mc, kc, nc],
                "z3_verdict": "PASS",
                "median_ns": med_ns,
                "mca_ipc": ipc,
                "reward_score": reward,
            })
            evaluated.append(rec)
    mirror_report = None
    if mirror_target:
        from runtime.cloud_mirror import CloudMirrorClient
        mirror_report = CloudMirrorClient(mirror_target).sync_experience(store_path)
    winner = store.best_recipe(task_key)
    out = {
        "verdict": "PASS" if winner else "ABSTAIN",
        "task_key": task_key,
        "candidates_evaluated": len(evaluated),
        "selected_policy": winner,
        "all_trials": evaluated,
    }
    if mirror_report is not None:
        out["mirror_sync"] = mirror_report
    return out


DEFAULT_TRANSPOSE_TILES = [(8, 8), (16, 16), (32, 32), (64, 64)]

def learn_best_transpose_tiling(
    M: int = 256,
    N: int = 256,
    store_path: str | pathlib.Path = "/home/adminwslconfig/SUPEROPT_SAVED_WORK/LATEST/self_learning_experience.jsonl",
    candidates: list[tuple[int, int]] | None = None,
) -> dict:
    """K3 Self-Learning: evaluate Z3-verified 8x8 ZMM transpose cache tiles (Bm, Bn) on real hardware."""
    from frontend.tensor_kernels_avx512 import build_verified_transpose_2d_avx512

    store = SelfLearningExperienceStore(store_path)
    task_key = f"transpose_{M}x{N}"
    pool = candidates or DEFAULT_TRANSPOSE_TILES
    rng = np.random.default_rng(M * 31 + N)
    A = rng.uniform(-10.0, 10.0, size=(M, N)).astype(np.float64)
    B = np.zeros((N, M), dtype=np.float64)
    evaluated = []

    for bm, bn in pool:
        if bm > M or bn > N:
            continue
        with tempfile.TemporaryDirectory(prefix="superopt-k3-tr-") as td:
            proof, so_path = build_verified_transpose_2d_avx512(td, bm=bm, bn=bn)
            if proof.get("verdict") != "PASS":
                continue
            mca = analyze_so_mca(so_path)
            lib = ctypes.CDLL(str(so_path))
            fn = lib._mlir_ciface_transpose_kernel
            fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
            fn.restype = None
            B.fill(0.0)
            mA, mB = descriptor2d(A), descriptor2d(B)
            fn(ctypes.byref(mA), ctypes.byref(mB))
            np.testing.assert_array_equal(B, A.T)

            samples_ns = []
            for _ in range(9):
                t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                fn(ctypes.byref(mA), ctypes.byref(mB))
                t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                samples_ns.append(max(t1 - t0, 1))
            med_ns = int(statistics.median(samples_ns))
            ipc = float(mca.get("ipc") or 1.0)
            reward = round((1e9 / med_ns) * (1.0 + 0.1 * ipc), 4)
            rec = store.record({
                "task_key": task_key,
                "kernel_kind": "transpose_2d",
                "shape": [M, N],
                "tile": [bm, bn],
                "z3_verdict": "PASS",
                "median_ns": med_ns,
                "mca_ipc": ipc,
                "reward_score": reward,
            })
            evaluated.append(rec)

    winner = store.best_recipe(task_key)
    return {
        "verdict": "PASS" if winner else "ABSTAIN",
        "task_key": task_key,
        "candidates_evaluated": len(evaluated),
        "selected_policy": winner,
        "all_trials": evaluated,
    }

def learn_best_conv2d_policy(
    Hin: int = 128,
    Win: int = 128,
    Kh: int = 3,
    Kw: int = 3,
    store_path: str | pathlib.Path = "/home/adminwslconfig/SUPEROPT_SAVED_WORK/LATEST/self_learning_experience.jsonl",
) -> dict:
    """K3 Self-Learning: verify, benchmark, and record AVX-512 Conv2D policy on real hardware."""
    from frontend.tensor_kernels_avx512 import build_verified_conv2d_avx512

    store = SelfLearningExperienceStore(store_path)
    Hout, Wout = Hin - Kh + 1, Win - Kw + 1
    task_key = f"conv2d_{Hin}x{Win}_k{Kh}x{Kw}"
    rng = np.random.default_rng(Hin + Win + Kh + Kw)
    Img = rng.uniform(-1.0, 1.0, size=(Hin, Win)).astype(np.float64)
    Ker = rng.uniform(-1.0, 1.0, size=(Kh, Kw)).astype(np.float64)
    Out = np.zeros((Hout, Wout), dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="superopt-k3-conv-") as td:
        proof, so_path = build_verified_conv2d_avx512(td)
        if proof.get("verdict") != "PASS":
            return {"verdict": "ABSTAIN", "task_key": task_key}
        mca = analyze_so_mca(so_path)
        lib = ctypes.CDLL(str(so_path))
        fn = lib._mlir_ciface_conv2d_kernel
        fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
        fn.restype = None
        mIn, mK, mOut = descriptor2d(Img), descriptor2d(Ker), descriptor2d(Out)
        fn(ctypes.byref(mIn), ctypes.byref(mK), ctypes.byref(mOut))

        samples_ns = []
        for _ in range(9):
            t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            fn(ctypes.byref(mIn), ctypes.byref(mK), ctypes.byref(mOut))
            t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            samples_ns.append(max(t1 - t0, 1))
        med_ns = int(statistics.median(samples_ns))
        ipc = float(mca.get("ipc") or 1.0)
        reward = round((1e9 / med_ns) * (1.0 + 0.1 * ipc), 4)
        rec = store.record({
            "task_key": task_key,
            "kernel_kind": "conv2d",
            "shape": [Hin, Win, Kh, Kw],
            "tile": list((1, 8)),
            "z3_verdict": "PASS",
            "median_ns": med_ns,
            "mca_ipc": ipc,
            "reward_score": reward,
        })

    winner = store.best_recipe(task_key)
    return {
        "verdict": "PASS" if winner else "ABSTAIN",
        "task_key": task_key,
        "candidates_evaluated": 1,
        "selected_policy": winner,
        "all_trials": [rec],
    }
