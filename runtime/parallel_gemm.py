"""Stage 2 (v0.38.0): Z3 Race-Free Multi-Threaded AVX-512 GEMM Executor (GIL-released ctypes threads)."""
import ctypes
import pathlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import z3

from frontend.gemm_avx512 import MemRef2D, descriptor2d

def prove_row_partition_race_free(num_threads: int = 4) -> dict:
    """Formally prove in Z3 that disjoint row-slice partitioning across threads has zero write-write data races."""
    if num_threads < 1:
        raise ValueError("INVALID_THREAD_COUNT")
    M, T, t1, t2, i1, i2 = z3.Ints("M T t1 t2 i1 i2")
    valid = z3.And(M >= 1, T >= 1, 0 <= t1, t1 < T, 0 <= t2, t2 < T, t1 != t2)
    r1_start = (t1 * M) / T
    r1_end = ((t1 + 1) * M) / T
    r2_start = (t2 * M) / T
    r2_end = ((t2 + 1) * M) / T
    in_slices = z3.And(r1_start <= i1, i1 < r1_end, r2_start <= i2, i2 < r2_end)

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(valid, in_slices, i1 == i2)
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "race_free_proven": True,
            "partition_strategy": "DISJOINT_ROW_SLICES",
            "threads": num_threads,
        }
    return {"verdict": "FAIL"}

class ParallelGemmExecutor:
    """Executes verified AVX-512 GEMM across multiple OS threads using GIL-free ctypes calls."""

    def __init__(self, so_path: str | pathlib.Path, num_threads: int = 4, symbol_name: str = "_mlir_ciface_gemm_kernel"):
        self.so_path = pathlib.Path(so_path)
        self.num_threads = max(1, int(num_threads))
        self.race_proof = prove_row_partition_race_free(self.num_threads)
        if self.race_proof.get("verdict") != "PASS":
            raise RuntimeError("PARALLEL_RACE_FREEDOM_PROOF_FAILED")
        self.lib = ctypes.CDLL(str(self.so_path))
        self.fn = getattr(self.lib, symbol_name)

    def run_u64(self, A: np.ndarray, B: np.ndarray, C: np.ndarray, alpha: int = 1, beta: int = 0) -> None:
        self.fn.argtypes = [
            ctypes.POINTER(MemRef2D),
            ctypes.POINTER(MemRef2D),
            ctypes.POINTER(MemRef2D),
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        self.fn.restype = None
        M = A.shape[0]
        threads = min(self.num_threads, M)
        if threads <= 1:
            mA, mB, mC = descriptor2d(A), descriptor2d(B), descriptor2d(C)
            self.fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), int(alpha), int(beta))
            return

        def _worker(tid: int):
            r0 = (tid * M) // threads
            r1 = ((tid + 1) * M) // threads
            if r0 >= r1:
                return
            mA = descriptor2d(A[r0:r1, :])
            mB = descriptor2d(B)
            mC = descriptor2d(C[r0:r1, :])
            self.fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), int(alpha), int(beta))

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(_worker, range(threads)))

    def run_f64(self, A: np.ndarray, B: np.ndarray, C: np.ndarray, alpha: float = 1.0, beta: float = 0.0) -> None:
        self.fn.argtypes = [
            ctypes.POINTER(MemRef2D),
            ctypes.POINTER(MemRef2D),
            ctypes.POINTER(MemRef2D),
            ctypes.c_double,
            ctypes.c_double,
        ]
        self.fn.restype = None
        M = A.shape[0]
        threads = min(self.num_threads, M)
        if threads <= 1:
            mA, mB, mC = descriptor2d(A), descriptor2d(B), descriptor2d(C)
            self.fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), float(alpha), float(beta))
            return

        def _worker(tid: int):
            r0 = (tid * M) // threads
            r1 = ((tid + 1) * M) // threads
            if r0 >= r1:
                return
            mA = descriptor2d(A[r0:r1, :])
            mB = descriptor2d(B)
            mC = descriptor2d(C[r0:r1, :])
            self.fn(ctypes.byref(mA), ctypes.byref(mB), ctypes.byref(mC), float(alpha), float(beta))

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(_worker, range(threads)))
