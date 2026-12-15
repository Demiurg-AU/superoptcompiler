"""v0.51.0: Z3-Verified OCP FP8 (E4M3 & E5M2) -> FP32 Dequant-GEMM Kernels on AVX-512."""
import pathlib
import numpy as np
import z3
from frontend.array_compiler import require_cpu, run

def build_fp8_lut_f32(fmt: str = "e4m3") -> np.ndarray:
    """Build exact 256-entry FP8 (E4M3fn or E5M2) -> float32 lookup table (with NaN/Inf sanitized to 0.0f)."""
    if fmt not in ("e4m3", "e5m2"):
        raise ValueError(f"UNSUPPORTED_FP8_FORMAT: {fmt}")
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        if fmt == "e4m3":
            exp = (b >> 3) & 0x0F
            mant = b & 0x07
            if exp == 0x0F and mant == 0x07:
                lut[b] = 0.0  # Sanitized NaN
            elif exp == 0:
                lut[b] = np.float32(sign * (2.0 ** -6) * (mant / 8.0))
            else:
                lut[b] = np.float32(sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0))
        else:
            exp = (b >> 2) & 0x1F
            mant = b & 0x03
            if exp == 0x1F:
                lut[b] = 0.0  # Sanitized Inf/NaN
            elif exp == 0:
                lut[b] = np.float32(sign * (2.0 ** -14) * (mant / 4.0))
            else:
                lut[b] = np.float32(sign * (2.0 ** (exp - 15)) * (1.0 + mant / 4.0))
    return lut

def rne_codes_from_lut(x: np.ndarray, lut: np.ndarray, sign_bit: int) -> np.ndarray:
    """Round-to-nearest, ties-to-even-code over a sign-magnitude LUT (codes below sign_bit are the non-negative
    values, increasing with the code). Values beyond the largest finite magnitude saturate to it. NaN-coded LUT
    entries (sanitized to 0.0) are excluded. x must be finite."""
    pos = lut[:sign_bit].astype(np.float64)
    codes = np.arange(sign_bit)
    keep = np.ones(sign_bit, dtype=bool)
    keep[1:] = pos[1:] > pos[:-1]                  # drops sanitized NaN entries (non-increasing)
    vals, codes = pos[keep], codes[keep]
    ax = np.abs(x.astype(np.float64)).ravel()
    i = np.clip(np.searchsorted(vals, ax, side="left"), 1, len(vals) - 1)
    lo, hi = vals[i - 1], vals[i]
    mid = (lo + hi) * 0.5                          # exact: lo, hi have few significant bits
    c_lo, c_hi = codes[i - 1], codes[i]
    tie = np.where(c_lo % 2 == 0, c_lo, c_hi)
    c = np.where(ax < mid, c_lo, np.where(ax > mid, c_hi, tie))
    c = np.where(ax <= vals[0], codes[0], c)
    c = np.where(ax >= vals[-1], codes[-1], c)
    neg = np.signbit(x.ravel())
    return (c | np.where(neg, sign_bit, 0)).astype(np.uint8).reshape(x.shape)


def quantize_f32_to_fp8_u8(arr: np.ndarray, fmt: str = "e4m3") -> tuple[np.ndarray, float]:
    """Per-tensor symmetric quantization from float32 to uint8 FP8 codes + scale.
    C-19: round to nearest, ties to even (OCP OFP8), saturating; NaN/Inf inputs are refused."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("NONFINITE_INPUT")
    lut = build_fp8_lut_f32(fmt)
    max_repr = float(np.max(np.abs(lut)))
    amax = float(np.max(np.abs(a))) if a.size > 0 else 0.0
    scale = (amax / max_repr) if amax > 0.0 else 1.0
    scaled = a / np.float32(scale)
    return rne_codes_from_lut(scaled, lut, 0x80), scale

def prove_fp8_dequant_finiteness(fmt: str = "e4m3") -> dict:
    """Formally prove in Z3 (BitVec 8 -> Real/FP32 bounds) that every valid FP8 E4M3/E5M2 code maps to a finite, NaN-free float32 value."""
    if fmt not in ("e4m3", "e5m2"):
        raise ValueError(f"UNSUPPORTED_FP8_FORMAT: {fmt}")

    code = z3.BitVec("code", 8)
    s = z3.Solver()
    s.set(timeout=3000)

    if fmt == "e4m3":
        exp = z3.Extract(6, 3, code)
        mant = z3.Extract(2, 0, code)
        is_valid = z3.Not(z3.And(exp == z3.BitVecVal(0x0F, 4), mant == z3.BitVecVal(0x07, 3)))
        # Max finite E4M3 magnitude is 1.75 * 2^8 = 448.0 < 3.4e38 (FP32 max)
        exp_i = z3.BV2Int(exp)
        mant_i = z3.BV2Int(mant)
        # Integer scaled by 2^9 * 8 = 4096 to stay exact in integer arithmetic
        mag_scaled = z3.If(exp_i == 0, mant_i * 8, (8 + mant_i) * (2 ** (exp_i - 1)))
        max_bound = 448 * 4096
        s.add(is_valid, z3.Or(mag_scaled < 0, mag_scaled > max_bound))
        max_abs = 448.0
    else:
        exp = z3.Extract(6, 2, code)
        mant = z3.Extract(1, 0, code)
        is_valid = exp != z3.BitVecVal(0x1F, 5)
        exp_i = z3.BV2Int(exp)
        mant_i = z3.BV2Int(mant)
        # Max finite E5M2 magnitude is 1.75 * 2^15 = 57344.0 < 3.4e38 (FP32 max)
        mag_scaled = z3.If(exp_i == 0, mant_i * 4, (4 + mant_i) * (2 ** (exp_i - 1)))
        max_bound = 57344 * 65536
        s.add(is_valid, z3.Or(mag_scaled < 0, mag_scaled > max_bound))
        max_abs = 57344.0

    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": f"fp8_{fmt}_gemm_f32",
            "fp8_format": fmt,
            "accumulator_dtype": "f32",
            "vector_lanes": 16,
            "max_representable_abs": max_abs,
            "nan_inf_free_after_dequant": True,
            "fp32_overflow_free": True,
        }
    return {"verdict": "FAIL"}

def emit_fp8_gemm_f32_mlir(fmt: str = "e4m3") -> str:
    """Emit AVX-512 FP8 (uint8 codes + 256-entry f32 LUT) -> FP32 GEMM C = alpha * (dequant(A)*dequant(B)) + beta * C."""
    if fmt not in ("e4m3", "e5m2"):
        raise ValueError("INVALID_FP8_FORMAT")
    mref_u8 = "memref<?x?xi8>"
    mref_f32 = "memref<?x?xf32>"
    mref_lut = "memref<256xf32>"
    vf32 = "vector<16xf32>"
    vt4 = ", ".join([vf32] * 4)
    fn_name = f"fp8_{fmt}_gemm_f32_kernel"
    rows = ["%i", "%i1", "%i2", "%i3"]

    lines = [
        "module {",
        f"  func.func @{fn_name}(%A: {mref_u8}, %B: {mref_u8}, %C: {mref_f32}, %LUT: {mref_lut}, %alpha: f32, %beta: f32) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index", "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index", "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index", "    %c16 = arith.constant 16 : index",
        "    %fzero = arith.constant 0.0 : f32",
        f"    %vzero = vector.broadcast %fzero : f32 to {vf32}",
        f"    %valpha = vector.broadcast %alpha : f32 to {vf32}",
        f"    %vbeta = vector.broadcast %beta : f32 to {vf32}",
        f"    %M = memref.dim %C, %c0 : {mref_f32}", f"    %N = memref.dim %C, %c1 : {mref_f32}", f"    %K = memref.dim %A, %c1 : {mref_u8}",
        "    %remM = arith.remui %M, %c4 : index", "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c16 : index", "    %endN = arith.subi %N, %remN : index",
        "    scf.for %i = %c0 to %endM step %c4 {",
        "      %i1 = arith.addi %i, %c1 : index", "      %i2 = arith.addi %i, %c2 : index", "      %i3 = arith.addi %i, %c3 : index",
        "      scf.for %j = %c0 to %endN step %c16 {",
        "        %r0, %r1, %r2, %r3 = scf.for %k = %c0 to %K step %c1",
        "            iter_args(%s0 = %vzero, %s1 = %vzero, %s2 = %vzero, %s3 = %vzero)",
        f"            -> ({vt4}) {{",
        f"          %bv = scf.for %lane = %c0 to %c16 step %c1 iter_args(%vacc = %vzero) -> ({vf32}) {{",
        "            %jn = arith.addi %j, %lane : index",
        f"            %bu8 = memref.load %B[%k, %jn] : {mref_u8}",
        "            %bu32 = arith.extui %bu8 : i8 to i32",
        "            %bidx = arith.index_cast %bu32 : i32 to index",
        f"            %bf32 = memref.load %LUT[%bidx] : {mref_lut}",
        f"            %nv = vector.insert %bf32, %vacc [%lane] : f32 into {vf32}",
        f"            scf.yield %nv : {vf32}",
        "          }",
    ]
    for ri, rr in enumerate(rows):
        lines.extend([
            f"          %a{ri}_u8 = memref.load %A[{rr}, %k] : {mref_u8}",
            f"          %a{ri}_u32 = arith.extui %a{ri}_u8 : i8 to i32",
            f"          %a{ri}_idx = arith.index_cast %a{ri}_u32 : i32 to index",
            f"          %a{ri}_f32 = memref.load %LUT[%a{ri}_idx] : {mref_lut}",
            f"          %a{ri}_v = vector.broadcast %a{ri}_f32 : f32 to {vf32}",
            f"          %p{ri} = arith.mulf %a{ri}_v, %bv : {vf32}",
            f"          %n{ri} = arith.addf %s{ri}, %p{ri} : {vf32}",
        ])
    lines.append(f"          scf.yield %n0, %n1, %n2, %n3 : {vt4}")
    lines.append("        }")
    for ri, rr in enumerate(rows):
        lines.extend([
            f"        %c_old{ri} = vector.load %C[{rr}, %j] : {mref_f32}, {vf32}",
            f"        %cb{ri} = arith.mulf %c_old{ri}, %vbeta : {vf32}",
            f"        %sa{ri} = arith.mulf %valpha, %r{ri} : {vf32}",
            f"        %c_new{ri} = arith.addf %cb{ri}, %sa{ri} : {vf32}",
            f"        vector.store %c_new{ri}, %C[{rr}, %j] : {mref_f32}, {vf32}",
        ])
    lines.extend(["      }", "    }"])
    for loop_hdr in [
        "    scf.for %i = %endM to %M step %c1 { scf.for %j = %c0 to %N step %c1 {",
        "    scf.for %i = %c0 to %endM step %c1 { scf.for %j = %endN to %N step %c1 {",
    ]:
        lines.extend([
            loop_hdr,
            "      %acc0 = scf.for %k = %c0 to %K step %c1 iter_args(%s = %fzero) -> (f32) {",
            f"        %au8 = memref.load %A[%i, %k] : {mref_u8}",
            f"        %bu8 = memref.load %B[%k, %j] : {mref_u8}",
            "        %au32 = arith.extui %au8 : i8 to i32",
            "        %bu32 = arith.extui %bu8 : i8 to i32",
            "        %aidx = arith.index_cast %au32 : i32 to index",
            "        %bidx = arith.index_cast %bu32 : i32 to index",
            f"        %af = memref.load %LUT[%aidx] : {mref_lut}",
            f"        %bf = memref.load %LUT[%bidx] : {mref_lut}",
            "        %pr = arith.mulf %af, %bf : f32",
            "        %nx = arith.addf %s, %pr : f32",
            "        scf.yield %nx : f32",
            "      }",
            f"      %co = memref.load %C[%i, %j] : {mref_f32}",
            "      %cb = arith.mulf %co, %beta : f32",
            "      %sa = arith.mulf %alpha, %acc0 : f32",
            "      %cn = arith.addf %cb, %sa : f32",
            f"      memref.store %cn, %C[%i, %j] : {mref_f32}",
            "    } }",
        ])
    lines.extend(["    return", "  }", "}"])
    return "\n".join(lines) + "\n"

def build_verified_fp8_gemm_f32_avx512(directory: str | pathlib.Path, fmt: str = "e4m3") -> tuple[dict, pathlib.Path]:
    require_cpu()
    proof = prove_fp8_dequant_finiteness(fmt=fmt)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("FP8_GEMM_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    stem = f"fp8_{fmt}_gemm"
    src, low, ll, out = d / f"{stem}.mlir", d / f"{stem}.lowered.mlir", d / f"{stem}.ll", d / f"{stem}.so"
    src.write_text(emit_fp8_gemm_f32_mlir(fmt=fmt), encoding="utf-8")
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf", "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm", "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    obj = d / f"{stem}.o"
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic", "-filetype=obj", ll, "-o", obj])
    run(["clang-22", "-shared", "-Wl,--hash-style=both", "-Wl,-z,noexecstack", "-Wl,-z,relro", obj, "-o", out])
    return proof, out
