"""C-27: the mixed-precision OPERATORS (not only the format conversions) against exact references and derived bounds.

    python3 scripts/portability/mixed_precision_operators.py OUT.json

Execution class NATIVE_EXECUTION_NON_TIGERLAKE: the kernels are built with LLVM 22 (LLVM22 shim on PATH) and run on
this host; the repository's Tiger Lake gate is replaced IN THIS PROCESS ONLY by the Tiger Lake flag set minus
avx512_vp2intersect (absent here). The repository code is not changed.

Reference: exact rationals from the DECODED inputs (runtime.mixed_precision, independent of the kernels).
Bound per output (fp32 kernels, separate mul/add, no FMA — C-18): every narrow product is exact in fp32
(C-19), so |out - exact| <= gamma_{K+1} (|alpha| sum|a b| + |beta c0|).
Chains (fp32 -> narrow -> GEMM): the quantization error is bounded by half the local spacing times the scale,
propagated to first order with its exact second-order term."""
from __future__ import annotations

import ctypes
import json
import math
import sys
import tempfile
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _alt_gate():
    import runtime.cpu_contract as cc
    req = cc.REQUIRED_FLAGS - {"avx512_vp2intersect"}
    flags = set()
    for line in open("/proc/cpuinfo"):
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break

    def gate(*a, **k):
        miss = req - flags
        if miss:
            raise RuntimeError("CPU_COMPATIBILITY_HOLD:NON_TIGERLAKE_GATE_MISSING:" + ",".join(sorted(miss)))
        return {"profile": "NON_TIGERLAKE_ALT_GATE"}
    cc.require_cpu = gate
    return sorted(cc.REQUIRED_FLAGS - flags)


MISSING_VS_TIGERLAKE = _alt_gate()

from frontend.bf16_avx512 import MemRef2D, build_verified_bf16_gemm_f32_avx512, descriptor2d, float32_to_bf16_u16  # noqa: E402
from frontend.fp8_avx512 import build_fp8_lut_f32, build_verified_fp8_gemm_f32_avx512, quantize_f32_to_fp8_u8  # noqa: E402
from frontend.hadamard_mxfp4_avx512 import (MXFP4_E2M1_LUT, build_verified_hadamard_mxfp4_avx512,  # noqa: E402
                                            quantize_pack_mxfp4_u8, unpack_mxfp4_u8_to_f32)
from frontend.vnni_int8_avx512 import MAX_SAFE_INT8_K, build_verified_int8_vnni_gemm_avx512  # noqa: E402
from runtime import mixed_precision as mp  # noqa: E402

U = Fr(1, 2 ** 24)


def gamma(n):
    return n * U / (1 - n * U)


class MemRef1D(ctypes.Structure):
    _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                ("sizes", ctypes.c_int64 * 1), ("strides", ctypes.c_int64 * 1)]


def d1(a):
    return MemRef1D(a.ctypes.data, a.ctypes.data, 0, (a.shape[0],), (1,))


def _gemm_check(Av, Bv, C0, out, alpha, beta, K):
    return mp.gemm_bound_check(Av, Bv, C0.tolist(), out.tolist(), alpha, beta, K)


def bf16_gemm(work: Path, rng) -> dict:
    proof, so = build_verified_bf16_gemm_f32_avx512(work / "bf16")
    fn = ctypes.CDLL(str(so))._mlir_ciface_bf16_gemm_f32_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3 + [ctypes.c_float, ctypes.c_float]
    res = {"proof": proof.get("verdict")}
    M, N, K = 13, 35, 41
    A32 = rng.uniform(-2, 2, (M, K)).astype(np.float32)
    B32 = rng.uniform(-2, 2, (K, N)).astype(np.float32)
    A16, B16 = float32_to_bf16_u16(A32), float32_to_bf16_u16(B32)
    C0 = rng.uniform(-1, 1, (M, N)).astype(np.float32)
    out = C0.copy()
    alpha, beta = 1.5, -0.25
    fn(ctypes.byref(descriptor2d(A16)), ctypes.byref(descriptor2d(B16)), ctypes.byref(descriptor2d(out)), alpha, beta)
    Av = [[mp.decode("bf16", int(c)) for c in row] for row in A16]
    Bv = [[mp.decode("bf16", int(c)) for c in row] for row in B16]
    res["gemm_vs_exact"] = _gemm_check(Av, Bv, C0, out, alpha, beta, K)
    # chain fp32 -> bf16 (RNE, |rel| <= 2^-9) -> GEMM, against the fp32-exact product
    worst = Fr(0)
    for i in range(M):
        for j in range(N):
            exact32 = Fr(alpha) * sum(Fr(float(A32[i, k])) * Fr(float(B32[k, j])) for k in range(K)) + Fr(beta) * Fr(float(C0[i, j]))
            A1 = sum(abs(Fr(float(A32[i, k])) * Fr(float(B32[k, j]))) for k in range(K))
            q = Fr(1, 2 ** 8)                       # relative RNE error of bf16 (u = 2^-8 for 8-bit significand)
            chain = abs(Fr(alpha)) * A1 * (2 * q + q * q) * (1 + gamma(K + 1)) + \
                gamma(K + 1) * (abs(Fr(alpha)) * A1 * (1 + q) ** 2 + abs(Fr(beta) * Fr(float(C0[i, j]))))
            err = abs(Fr(float(out[i, j])) - exact32)
            if err > chain:
                res["chain_fp32_bf16_gemm"] = {"status": "FAIL", "at": [i, j]}
                break
            worst = max(worst, err / chain)
        else:
            continue
        break
    res.setdefault("chain_fp32_bf16_gemm", {"status": "PASS", "max_err_over_bound": float(worst)})
    # NaN / Inf propagation (IEEE): a NaN in row 2 of A poisons exactly row 2; Inf*0 gives NaN
    A16n = A16.copy()
    A16n[2, 5] = 0x7FC0
    outn = C0.copy()
    fn(ctypes.byref(descriptor2d(A16n)), ctypes.byref(descriptor2d(B16)), ctypes.byref(descriptor2d(outn)), alpha, beta)
    rows_nan = sorted(set(np.argwhere(np.isnan(outn))[:, 0].tolist()))
    res["nan_propagation"] = {"status": "PASS" if rows_nan == [2] and np.isnan(outn[2]).all() else "FAIL",
                              "rows_with_nan": rows_nan}
    B16z = B16.copy()
    B16z[5, :] = 0
    A16i = A16.copy()
    A16i[3, 5] = 0x7F80                                   # +Inf times the zero row of B -> NaN in row 3
    outi = C0.copy()
    fn(ctypes.byref(descriptor2d(A16i)), ctypes.byref(descriptor2d(B16z)), ctypes.byref(descriptor2d(outi)), alpha, beta)
    res["inf_times_zero"] = {"status": "PASS" if np.isnan(outi[3]).all() and np.isfinite(np.delete(outi, 3, 0)).all() else "FAIL"}
    return res


def fp8_gemm(work: Path, rng, fmt: str) -> dict:
    proof, so = build_verified_fp8_gemm_f32_avx512(work / f"fp8{fmt}", fmt)
    fn = getattr(ctypes.CDLL(str(so)), f"_mlir_ciface_fp8_{fmt}_gemm_f32_kernel")
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3 + [ctypes.POINTER(MemRef1D), ctypes.c_float, ctypes.c_float]
    lut = build_fp8_lut_f32(fmt)
    name = {"e4m3": "e4m3fn", "e5m2": "e5m2"}[fmt]
    M, N, K = 9, 33, 37
    A32 = rng.standard_normal((M, K)).astype(np.float32)
    A32[0, 0] = 40.0                                       # an outlier
    B32 = rng.standard_normal((K, N)).astype(np.float32)
    A8, sa = quantize_f32_to_fp8_u8(A32, fmt)
    B8, sb = quantize_f32_to_fp8_u8(B32, fmt)
    C0 = rng.uniform(-1, 1, (M, N)).astype(np.float32)
    out = C0.copy()
    alpha, beta = float(np.float32(sa * sb)), 0.5
    fn(ctypes.byref(descriptor2d(A8)), ctypes.byref(descriptor2d(B8)), ctypes.byref(descriptor2d(out)), ctypes.byref(d1(lut)),
       alpha, beta)
    Av = [[mp.decode(name, int(c)) for c in row] for row in A8]
    Bv = [[mp.decode(name, int(c)) for c in row] for row in B8]
    res = {"proof": proof.get("verdict"), "scales": [sa, sb], "gemm_vs_exact": _gemm_check(Av, Bv, C0, out, alpha, beta, K)}
    # saturation of the quantizer: the outlier maps to the largest finite code, nothing becomes NaN
    res["outlier_code_is_max"] = int(A8[0, 0] & 0x7F) == max(c for c in range(0x80) if isinstance(mp.decode(name, c), Fr))
    flushed = int(np.sum((A8 & 0x7F) == 0)) - int(np.sum(A32 == 0))
    res["outlier_effect"] = {"values_flushed_to_zero_by_per_tensor_scale": flushed, "scale_a": sa}
    return res


def mxfp4_gemm(work: Path, rng) -> dict:
    proof, so = build_verified_hadamard_mxfp4_avx512(work / "mx", mode="mxfp4_gemm")
    fn = ctypes.CDLL(str(so))._mlir_ciface_mxfp4_gemm_f32_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3 + [ctypes.POINTER(MemRef1D), ctypes.c_float, ctypes.c_float]
    M, N, K = 7, 21, 32
    A32 = rng.uniform(-3, 3, (M, K)).astype(np.float32)
    B32 = rng.uniform(-3, 3, (K, N)).astype(np.float32)
    Ap, sa = quantize_pack_mxfp4_u8(A32)
    BTp, sb = quantize_pack_mxfp4_u8(np.ascontiguousarray(B32.T))
    C0 = rng.uniform(-1, 1, (M, N)).astype(np.float32)
    out = C0.copy()
    alpha, beta = float(np.float32(sa * sb)), 0.5
    lut = np.ascontiguousarray(MXFP4_E2M1_LUT.astype(np.float32))
    fn(ctypes.byref(descriptor2d(Ap)), ctypes.byref(descriptor2d(BTp)), ctypes.byref(descriptor2d(out)), ctypes.byref(d1(lut)),
       alpha, beta)
    Au, Bu = unpack_mxfp4_u8_to_f32(Ap), unpack_mxfp4_u8_to_f32(BTp).T
    Av = [[Fr(float(x)) for x in row] for row in Au]
    Bv = [[Fr(float(x)) for x in row] for row in Bu]
    for row in Av + [list(r) for r in zip(*Bv)]:
        assert all(v in set(mp._positive_table("e2m1")[0]) or -v in set(mp._positive_table("e2m1")[0]) for v in row)
    return {"proof": proof.get("verdict"), "scaling": "one fp32 scale per tensor (project format), NOT OCP MX",
            "gemm_vs_exact": _gemm_check(Av, Bv, C0, out, alpha, beta, K)}


def int8_gemm(work: Path, rng) -> dict:
    proof, so = build_verified_int8_vnni_gemm_avx512(work / "i8")
    fn = ctypes.CDLL(str(so))._mlir_ciface_vnni_int8_gemm_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D)] * 3
    res = {"proof": proof.get("verdict")}
    M, N, K = 11, 37, 96
    A = rng.integers(-128, 128, (M, K), dtype=np.int8)
    B = rng.integers(-128, 128, (K, N), dtype=np.int8)
    C = np.zeros((M, N), np.int32)
    fn(ctypes.byref(descriptor2d(A)), ctypes.byref(descriptor2d(B)), ctypes.byref(descriptor2d(C)))
    res["random_exact"] = bool(np.array_equal(C.astype(np.int64), A.astype(np.int64) @ B.astype(np.int64)))
    K = MAX_SAFE_INT8_K                                    # worst case at the proven limit: every product 16384
    A = np.full((1, K), -128, np.int8)
    B = np.full((K, 16), -128, np.int8)
    C = np.zeros((1, 16), np.int32)
    fn(ctypes.byref(descriptor2d(A)), ctypes.byref(descriptor2d(B)), ctypes.byref(descriptor2d(C)))
    res["worst_case_at_limit"] = {"K": K, "expected": K * 16384, "all_equal": bool((C.astype(np.int64) == K * 16384).all())}
    return res


def main(out: Path) -> dict:
    rng = np.random.default_rng(27)
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        rep = {"class": "NATIVE_EXECUTION_NON_TIGERLAKE", "host_missing_vs_tigerlake": MISSING_VS_TIGERLAKE,
               "bf16_gemm": bf16_gemm(w, rng), "fp8_e4m3_gemm": fp8_gemm(w, rng, "e4m3"),
               "fp8_e5m2_gemm": fp8_gemm(w, rng, "e5m2"), "mxfp4_gemm": mxfp4_gemm(w, rng), "int8_gemm": int8_gemm(w, rng)}
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1, default=str))
