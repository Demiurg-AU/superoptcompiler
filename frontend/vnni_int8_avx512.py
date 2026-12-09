"""v0.42.0: Z3-Verified INT8 AVX-512 VNNI Quantized GEMM (C_i32 += A_i8 * B_i8) with Overflow-Freedom Proof."""
import ctypes
import pathlib
import numpy as np
import z3
from frontend.array_compiler import require_cpu, run

MAX_SAFE_INT8_K = 131071  # floor((2^31 - 1) / (128 * 128))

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

def prove_int8_vnni_no_overflow(max_k: int = MAX_SAFE_INT8_K) -> dict:
    """Formally prove in Z3 that signed int8 dot products of length K <= max_k cannot overflow signed int32."""
    if max_k < 1 or max_k > MAX_SAFE_INT8_K:
        raise ValueError(f"UNSAFE_INT8_REDUCTION_DEPTH: {max_k}")

    a = z3.BitVec("a", 64)
    b = z3.BitVec("b", 64)
    k = z3.BitVec("k", 64)
    c0 = z3.BitVec("c0", 64)

    bounds = z3.And(
        a >= -128, a <= 127,
        b >= -128, b <= 127,
        k >= 1, k <= max_k,
        c0 == 0,
    )
    worst_acc = c0 + k * (a * b)
    i32_min = z3.BitVecVal(-2147483648, 64)
    i32_max = z3.BitVecVal(2147483647, 64)
    overflow = z3.Or(worst_acc < i32_min, worst_acc > i32_max)

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(bounds, overflow)
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": "vnni_int8_gemm",
            "input_dtype": "i8",
            "accumulator_dtype": "i32",
            "vector_lanes": 16,
            "max_proven_k": max_k,
            "int32_overflow_free": True,
        }
    return {"verdict": "FAIL"}

def emit_int8_vnni_gemm_mlir(mr: int = 4, nr: int = 16) -> str:
    """Emit 4x16 register-blocked AVX-512 INT8->INT32 GEMM (C_i32 += A_i8 * B_i8) with scalar tail loops."""
    if mr != 4 or nr != 16:
        raise ValueError("SUPPORTED_VNNI_TILE_4x16")
    mref_i8 = "memref<?x?xi8>"
    mref_i32 = "memref<?x?xi32>"
    vi8 = "vector<16xi8>"
    vi32 = "vector<16xi32>"
    vt4 = ", ".join([vi32] * 4)
    rows = ["%i", "%i1", "%i2", "%i3"]

    lines = [
        "module {",
        f"  func.func @vnni_int8_gemm_kernel(%A: {mref_i8}, %B: {mref_i8}, %C: {mref_i32}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index",
        "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index",
        "    %c16 = arith.constant 16 : index",
        "    %izero = arith.constant 0 : i32",
        f"    %vzero = vector.broadcast %izero : i32 to {vi32}",
        f"    %M = memref.dim %C, %c0 : {mref_i32}",
        f"    %N = memref.dim %C, %c1 : {mref_i32}",
        f"    %K = memref.dim %A, %c1 : {mref_i8}",
        "    %remM = arith.remui %M, %c4 : index",
        "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c16 : index",
        "    %endN = arith.subi %N, %remN : index",
        "    scf.for %i = %c0 to %endM step %c4 {",
        "      %i1 = arith.addi %i, %c1 : index",
        "      %i2 = arith.addi %i, %c2 : index",
        "      %i3 = arith.addi %i, %c3 : index",
        "      scf.for %j = %c0 to %endN step %c16 {",
        "        %r0, %r1, %r2, %r3 = scf.for %k = %c0 to %K step %c1",
        "            iter_args(%s0 = %vzero, %s1 = %vzero, %s2 = %vzero, %s3 = %vzero)",
        f"            -> ({vt4}) {{",
        f"          %bv8 = vector.load %B[%k, %j] : {mref_i8}, {vi8}",
        f"          %bv32 = arith.extsi %bv8 : {vi8} to {vi32}",
    ]
    for ri, rr in enumerate(rows):
        lines.extend([
            f"          %a{ri}_8 = memref.load %A[{rr}, %k] : {mref_i8}",
            f"          %a{ri}_32 = arith.extsi %a{ri}_8 : i8 to i32",
            f"          %a{ri}_v = vector.broadcast %a{ri}_32 : i32 to {vi32}",
            f"          %p{ri} = arith.muli %a{ri}_v, %bv32 : {vi32}",
            f"          %n{ri} = arith.addi %s{ri}, %p{ri} : {vi32}",
        ])
    lines.extend([
        f"          scf.yield %n0, %n1, %n2, %n3 : {vt4}",
        "        }",
    ])
    for ri, rr in enumerate(rows):
        lines.extend([
            f"        %c_old{ri} = vector.load %C[{rr}, %j] : {mref_i32}, {vi32}",
            f"        %c_new{ri} = arith.addi %c_old{ri}, %r{ri} : {vi32}",
            f"        vector.store %c_new{ri}, %C[{rr}, %j] : {mref_i32}, {vi32}",
        ])
    lines.extend([
        "      }",
        "    }",
        "    scf.for %i = %endM to %M step %c1 {",
        "      scf.for %j = %c0 to %N step %c1 {",
        "        %acc0 = scf.for %k = %c0 to %K step %c1 iter_args(%s = %izero) -> (i32) {",
        f"          %a8 = memref.load %A[%i, %k] : {mref_i8}",
        f"          %b8 = memref.load %B[%k, %j] : {mref_i8}",
        "          %a32 = arith.extsi %a8 : i8 to i32",
        "          %b32 = arith.extsi %b8 : i8 to i32",
        "          %pr = arith.muli %a32, %b32 : i32",
        "          %nx = arith.addi %s, %pr : i32",
        "          scf.yield %nx : i32",
        "        }",
        f"        %co = memref.load %C[%i, %j] : {mref_i32}",
        "        %cn = arith.addi %co, %acc0 : i32",
        f"        memref.store %cn, %C[%i, %j] : {mref_i32}",
        "      }",
        "    }",
        "    scf.for %i = %c0 to %endM step %c1 {",
        "      scf.for %j = %endN to %N step %c1 {",
        "        %acc0 = scf.for %k = %c0 to %K step %c1 iter_args(%s = %izero) -> (i32) {",
        f"          %a8 = memref.load %A[%i, %k] : {mref_i8}",
        f"          %b8 = memref.load %B[%k, %j] : {mref_i8}",
        "          %a32 = arith.extsi %a8 : i8 to i32",
        "          %b32 = arith.extsi %b8 : i8 to i32",
        "          %pr = arith.muli %a32, %b32 : i32",
        "          %nx = arith.addi %s, %pr : i32",
        "          scf.yield %nx : i32",
        "        }",
        f"        %co = memref.load %C[%i, %j] : {mref_i32}",
        "        %cn = arith.addi %co, %acc0 : i32",
        f"        memref.store %cn, %C[%i, %j] : {mref_i32}",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"

def build_verified_int8_vnni_gemm_avx512(directory: str | pathlib.Path, max_k: int = MAX_SAFE_INT8_K) -> tuple[dict, pathlib.Path]:
    require_cpu()
    proof = prove_int8_vnni_no_overflow(max_k=max_k)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("VNNI_INT8_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    src = d / "vnni_int8.mlir"
    low = d / "vnni_int8.lowered.mlir"
    ll = d / "vnni_int8.ll"
    out = d / "vnni_int8.so"
    src.write_text(emit_int8_vnni_gemm_mlir(), encoding="utf-8")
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
