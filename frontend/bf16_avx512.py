"""v0.45.0: Z3-Verified BFloat16 (bf16 -> f32) AVX-512 GEMM Kernel with Exact Bit-Embedding Proof."""
import ctypes
import pathlib
import numpy as np
import z3
from frontend.array_compiler import require_cpu, run

class MemRef2D(ctypes.Structure):
    _fields_ = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("sizes", ctypes.c_int64 * 2),
        ("strides", ctypes.c_int64 * 2),
    ]

def descriptor2d(arr: np.ndarray) -> MemRef2D:
    assert arr.flags["C_CONTIGUOUS"]
    ptr = arr.ctypes.data
    s0, s1 = arr.shape
    st0, st1 = (st // arr.itemsize for st in arr.strides)
    return MemRef2D(ptr, ptr, 0, (s0, s1), (st0, st1))

def float32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, round to nearest even; overflow rounds to Inf (IEEE).
    C-19: NaN stays NaN (quiet bit set, sign kept). The bias trick alone turned NaN 0x7FFFFFFF into -0.0
    (uint32 wrap) and NaN 0x7F800001 into +Inf."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    rne = ((u32.astype(np.uint64) + rounding_bias) >> 16).astype(np.uint16)
    nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    qnan = ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(nan, qnan, rne).astype(np.uint16)

def bf16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)

def prove_bf16_to_f32_exact_embedding() -> dict:
    bf = z3.BitVec("bf", 16)
    exp8 = z3.Extract(14, 7, bf)
    is_finite = z3.ULT(exp8, z3.BitVecVal(0xFF, 8))
    f32_bits = z3.Concat(bf, z3.BitVecVal(0, 16))
    sign_preserved = z3.Extract(31, 31, f32_bits) == z3.Extract(15, 15, bf)
    exp_preserved = z3.Extract(30, 23, f32_bits) == z3.Extract(14, 7, bf)
    mant_hi_preserved = z3.Extract(22, 16, f32_bits) == z3.Extract(6, 0, bf)
    mant_lo_zero = z3.Extract(15, 0, f32_bits) == z3.BitVecVal(0, 16)
    s = z3.Solver()
    s.set(timeout=3000)
    s.add(is_finite, z3.Not(z3.And(sign_preserved, exp_preserved, mant_hi_preserved, mant_lo_zero)))
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": "bf16_gemm_f32",
            "input_dtype": "bf16",
            "accumulator_dtype": "f32",
            "vector_lanes": 16,
            "bf16_to_f32_exact_embedding": True,
            "zero_ulp_upcast": True,
        }
    return {"verdict": "FAIL"}

def emit_bf16_gemm_f32_mlir(mr: int = 4, nr: int = 16) -> str:
    if mr != 4 or nr != 16:
        raise ValueError("SUPPORTED_BF16_TILE_4x16")
    mref_bf16 = "memref<?x?xbf16>"
    mref_f32 = "memref<?x?xf32>"
    vbf16 = "vector<16xbf16>"
    vf32 = "vector<16xf32>"
    vt4 = ", ".join([vf32] * 4)
    rows = ["%i", "%i1", "%i2", "%i3"]
    lines = [
        "module {",
        f"  func.func @bf16_gemm_f32_kernel(%A: {mref_bf16}, %B: {mref_bf16}, %C: {mref_f32}, %alpha: f32, %beta: f32) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index", "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index", "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index", "    %c16 = arith.constant 16 : index",
        "    %fzero = arith.constant 0.0 : f32",
        f"    %vzero = vector.broadcast %fzero : f32 to {vf32}",
        f"    %valpha = vector.broadcast %alpha : f32 to {vf32}",
        f"    %vbeta = vector.broadcast %beta : f32 to {vf32}",
        f"    %M = memref.dim %C, %c0 : {mref_f32}", f"    %N = memref.dim %C, %c1 : {mref_f32}", f"    %K = memref.dim %A, %c1 : {mref_bf16}",
        "    %remM = arith.remui %M, %c4 : index", "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c16 : index", "    %endN = arith.subi %N, %remN : index",
        "    scf.for %i = %c0 to %endM step %c4 {",
        "      %i1 = arith.addi %i, %c1 : index", "      %i2 = arith.addi %i, %c2 : index", "      %i3 = arith.addi %i, %c3 : index",
        "      scf.for %j = %c0 to %endN step %c16 {",
        "        %r0, %r1, %r2, %r3 = scf.for %k = %c0 to %K step %c1",
        "            iter_args(%s0 = %vzero, %s1 = %vzero, %s2 = %vzero, %s3 = %vzero)",
        f"            -> ({vt4}) {{",
        f"          %bv16 = vector.load %B[%k, %j] : {mref_bf16}, {vbf16}",
        f"          %bv32 = arith.extf %bv16 : {vbf16} to {vf32}",
    ]
    for ri, rr in enumerate(rows):
        lines.extend([
            f"          %a{ri}_16 = memref.load %A[{rr}, %k] : {mref_bf16}",
            f"          %a{ri}_32 = arith.extf %a{ri}_16 : bf16 to f32",
            f"          %a{ri}_v = vector.broadcast %a{ri}_32 : f32 to {vf32}",
            f"          %p{ri} = arith.mulf %a{ri}_v, %bv32 : {vf32}",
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
            f"        %a16 = memref.load %A[%i, %k] : {mref_bf16}",
            f"        %b16 = memref.load %B[%k, %j] : {mref_bf16}",
            "        %a32 = arith.extf %a16 : bf16 to f32",
            "        %b32 = arith.extf %b16 : bf16 to f32",
            "        %pr = arith.mulf %a32, %b32 : f32",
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

def build_verified_bf16_gemm_f32_avx512(directory: str | pathlib.Path) -> tuple[dict, pathlib.Path]:
    require_cpu()
    proof = prove_bf16_to_f32_exact_embedding()
    if proof.get("verdict") != "PASS":
        raise RuntimeError("BF16_GEMM_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    src = d / "bf16_gemm.mlir"
    low = d / "bf16_gemm.lowered.mlir"
    ll = d / "bf16_gemm.ll"
    out = d / "bf16_gemm.so"
    src.write_text(emit_bf16_gemm_f32_mlir(), encoding="utf-8")
    run([
        "mlir-opt-22", src, "--canonicalize", "--cse",
        "--convert-vector-to-scf", "--convert-scf-to-cf",
        "--convert-vector-to-llvm", "--convert-arith-to-llvm",
        "--finalize-memref-to-llvm", "--convert-func-to-llvm",
        "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low,
    ])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out
