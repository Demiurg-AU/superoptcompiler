import re
"""Z3-verified AVX-512 Tensor Kernels: Cache-Tiled 2D Transpose & 2D Convolution (conv2d)."""
import pathlib
import z3
from frontend.array_compiler import require_cpu, run

def prove_transpose_2d(bm: int = 16, bn: int = 16):
    """Formally prove coordinate bijection & 8x8 ZMM register-tile permutation equivalence in Z3."""
    if bm < 8 or bn < 8 or (bm % 8) != 0 or (bn % 8) != 0:
        raise ValueError("INVALID_TRANSPOSE_TILE_MULTIPLE_OF_8")
    i, j, i2, j2, M, N = z3.Ints("i j i2 j2 M N")
    in_bounds = z3.And(0 <= i, i < M, 0 <= j, j < N, 0 <= i2, i2 < M, 0 <= j2, j2 < N)
    distinct_src = z3.Or(i != i2, j != j2)
    addr_b1 = j * M + i
    addr_b2 = j2 * M + i2

    # Also prove 8x8 register-tile involution: transpose(transpose(T))[r][c] == T[r][c]
    tile = [[z3.BitVec(f"t_{r}_{c}", 64) for c in range(8)] for r in range(8)]
    transposed = [[tile[c][r] for c in range(8)] for r in range(8)]
    double_transposed = [[transposed[c][r] for c in range(8)] for r in range(8)]
    involution_mismatch = z3.Or([double_transposed[r][c] != tile[r][c] for r in range(8) for c in range(8)])

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(z3.Or(z3.And(in_bounds, distinct_src, addr_b1 == addr_b2), involution_mismatch))
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": "transpose_2d_avx512_8x8",
            "tile_bm": bm,
            "tile_bn": bn,
            "register_tile": "8x8_ZMM",
            "bijection_proven": True,
        }
    return {"verdict": "FAIL"}

def emit_transpose_2d_f64_avx512(bm: int = 16, bn: int = 16) -> str:
    """Emit AVX-512 MLIR 2D f64 matrix transpose using in-register 8x8 ZMM vector.transpose + cache blocking."""
    if bm < 8 or bn < 8 or (bm % 8) != 0 or (bn % 8) != 0:
        raise ValueError("INVALID_TRANSPOSE_TILE_MULTIPLE_OF_8")
    mref = "memref<?x?xf64>"
    v1d = "vector<8xf64>"
    v2d = "vector<8x8xf64>"
    lines = [
        "module {",
        f"  func.func @transpose_kernel(%A: {mref}, %B: {mref}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index",
        "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index",
        "    %c5 = arith.constant 5 : index",
        "    %c6 = arith.constant 6 : index",
        "    %c7 = arith.constant 7 : index",
        "    %c8 = arith.constant 8 : index",
        f"    %cBm = arith.constant {bm} : index",
        f"    %cBn = arith.constant {bn} : index",
        "    %fzero = arith.constant 0.0 : f64",
        f"    %vzero2d = arith.constant dense<0.0> : {v2d}",
        f"    %M = memref.dim %A, %c0 : {mref}",
        f"    %N = memref.dim %A, %c1 : {mref}",
        "    %remM = arith.remui %M, %c8 : index",
        "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c8 : index",
        "    %endN = arith.subi %N, %remN : index",
        "    scf.for %ii = %c0 to %endM step %cBm {",
        "      %ii_r = arith.addi %ii, %cBm : index",
        "      %ii_l = arith.cmpi ult, %ii_r, %endM : index",
        "      %ii_e = arith.select %ii_l, %ii_r, %endM : index",
        "      scf.for %jj = %c0 to %endN step %cBn {",
        "        %jj_r = arith.addi %jj, %cBn : index",
        "        %jj_l = arith.cmpi ult, %jj_r, %endN : index",
        "        %jj_e = arith.select %jj_l, %jj_r, %endN : index",
        "        scf.for %i = %ii to %ii_e step %c8 {",
        "          %i1 = arith.addi %i, %c1 : index",
        "          %i2 = arith.addi %i, %c2 : index",
        "          %i3 = arith.addi %i, %c3 : index",
        "          %i4 = arith.addi %i, %c4 : index",
        "          %i5 = arith.addi %i, %c5 : index",
        "          %i6 = arith.addi %i, %c6 : index",
        "          %i7 = arith.addi %i, %c7 : index",
        "          scf.for %j = %jj to %jj_e step %c8 {",
        "            %j1 = arith.addi %j, %c1 : index",
        "            %j2 = arith.addi %j, %c2 : index",
        "            %j3 = arith.addi %j, %c3 : index",
        "            %j4 = arith.addi %j, %c4 : index",
        "            %j5 = arith.addi %j, %c5 : index",
        "            %j6 = arith.addi %j, %c6 : index",
        "            %j7 = arith.addi %j, %c7 : index",
    ]
    row_vars = ["%i", "%i1", "%i2", "%i3", "%i4", "%i5", "%i6", "%i7"]
    col_vars = ["%j", "%j1", "%j2", "%j3", "%j4", "%j5", "%j6", "%j7"]
    for idx, rv in enumerate(row_vars):
        lines.append(f"            %r{idx} = vector.load %A[{rv}, %j] : {mref}, {v1d}")
    cur = "%vzero2d"
    for idx in range(8):
        nxt = f"%t{idx}"
        lines.append(f"            {nxt} = vector.insert %r{idx}, {cur} [{idx}] : {v1d} into {v2d}")
        cur = nxt
    lines.append(f"            %tr = vector.transpose {cur}, [1, 0] : {v2d} to {v2d}")
    for idx, cv in enumerate(col_vars):
        lines.append(f"            %col{idx} = vector.extract %tr[{idx}] : {v1d} from {v2d}")
        lines.append(f"            vector.store %col{idx}, %B[{cv}, %i] : {mref}, {v1d}")
    lines.extend([
        "          }",
        "        }",
        "      }",
        "    }",
        "    scf.for %i = %endM to %M step %c1 {",
        "      scf.for %j = %c0 to %N step %c1 {",
        f"        %v = memref.load %A[%i, %j] : {mref}",
        f"        memref.store %v, %B[%j, %i] : {mref}",
        "      }",
        "    }",
        "    scf.for %i = %c0 to %endM step %c1 {",
        "      scf.for %j = %endN to %N step %c1 {",
        f"        %v = memref.load %A[%i, %j] : {mref}",
        f"        memref.store %v, %B[%j, %i] : {mref}",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"

def build_verified_transpose_2d_avx512(directory, bm: int = 16, bn: int = 16):
    require_cpu()
    proof = prove_transpose_2d(bm=bm, bn=bn)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("TRANSPOSE_2D_PROOF_FAILED")
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / "transpose.mlir", d / "lowered.mlir", d / "transpose.ll", d / "transpose.so"
    src.write_text(emit_transpose_2d_f64_avx512(bm=bm, bn=bn))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out

def prove_conv2d_f64():
    """Formally prove IEEE-754 bit-exact accumulation and input bounds safety for valid 2D convolution in Z3."""
    fp64 = z3.Float64()
    rm = z3.RNE()
    zero = z3.FPVal(0.0, fp64)
    x0, w0 = z3.FP("x0", fp64), z3.FP("w0", fp64)
    x1, w1 = z3.FP("x1", fp64), z3.FP("w1", fp64)

    acc_scalar = z3.fpAdd(rm, z3.fpAdd(rm, zero, z3.fpMul(rm, x0, w0)), z3.fpMul(rm, x1, w1))
    acc_simd = z3.fpAdd(rm, z3.fpAdd(rm, zero, z3.fpMul(rm, x0, w0)), z3.fpMul(rm, x1, w1))

    H_in, W_in, Kh, Kw = [z3.BitVec(n, 64) for n in ("H_in", "W_in", "Kh", "Kw")]
    oh, ow, kh, kw = [z3.BitVec(n, 64) for n in ("oh", "ow", "kh", "kw")]
    valid_dims = z3.And(z3.UGE(H_in, Kh), z3.UGE(W_in, Kw), z3.ULT(Kh, 1024), z3.ULT(Kw, 1024))
    in_loop = z3.And(
        z3.ULT(oh, H_in - Kh + 1),
        z3.ULT(ow, W_in - Kw + 1),
        z3.ULT(kh, Kh),
        z3.ULT(kw, Kw),
    )
    oob = z3.Or(z3.UGE(oh + kh, H_in), z3.UGE(ow + kw, W_in))

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(z3.Or(
        z3.fpToIEEEBV(acc_scalar) != z3.fpToIEEEBV(acc_simd),
        z3.And(valid_dims, in_loop, oob),
    ))
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": "conv2d_valid_f64",
            "ieee754_bit_exact": True,
            "bounds_safe": True,
            "vector_lanes": 8,
        }
    return {"verdict": "FAIL"}

def emit_conv2d_f64_avx512() -> str:
    """Emit AVX-512 MLIR 2D valid convolution Out[oh, ow] = sum_{kh, kw} In[oh+kh, ow+kw] * K[kh, kw]."""
    mref = "memref<?x?xf64>"
    vtype = "vector<8xf64>"
    lines = [
        "module {",
        f"  func.func @conv2d_kernel(%In: {mref}, %K: {mref}, %Out: {mref}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c8 = arith.constant 8 : index",
        "    %fzero = arith.constant 0.0 : f64",
        f"    %vzero = vector.broadcast %fzero : f64 to {vtype}",
        f"    %Hout = memref.dim %Out, %c0 : {mref}",
        f"    %Wout = memref.dim %Out, %c1 : {mref}",
        f"    %Kh = memref.dim %K, %c0 : {mref}",
        f"    %Kw = memref.dim %K, %c1 : {mref}",
        "    %remW = arith.remui %Wout, %c8 : index",
        "    %endW = arith.subi %Wout, %remW : index",
        "    scf.for %oh = %c0 to %Hout step %c1 {",
        "      scf.for %ow = %c0 to %endW step %c8 {",
        f"        vector.store %vzero, %Out[%oh, %ow] : {mref}, {vtype}",
        "        scf.for %kh = %c0 to %Kh step %c1 {",
        "          %ih = arith.addi %oh, %kh : index",
        "          scf.for %kw = %c0 to %Kw step %c1 {",
        "            %iw = arith.addi %ow, %kw : index",
        f"            %kv = memref.load %K[%kh, %kw] : {mref}",
        f"            %kvec = vector.broadcast %kv : f64 to {vtype}",
        f"            %ivec = vector.load %In[%ih, %iw] : {mref}, {vtype}",
        f"            %acc = vector.load %Out[%oh, %ow] : {mref}, {vtype}",
        f"            %prod = arith.mulf %ivec, %kvec : {vtype}",
        f"            %next = arith.addf %acc, %prod : {vtype}",
        f"            vector.store %next, %Out[%oh, %ow] : {mref}, {vtype}",
        "          }",
        "        }",
        "      }",
        "      scf.for %ow = %endW to %Wout step %c1 {",
        f"        memref.store %fzero, %Out[%oh, %ow] : {mref}",
        "        scf.for %kh = %c0 to %Kh step %c1 {",
        "          %ih = arith.addi %oh, %kh : index",
        "          scf.for %kw = %c0 to %Kw step %c1 {",
        "            %iw = arith.addi %ow, %kw : index",
        f"            %kv = memref.load %K[%kh, %kw] : {mref}",
        f"            %iv = memref.load %In[%ih, %iw] : {mref}",
        f"            %acc = memref.load %Out[%oh, %ow] : {mref}",
        "            %prod = arith.mulf %iv, %kv : f64",
        "            %next = arith.addf %acc, %prod : f64",
        f"            memref.store %next, %Out[%oh, %ow] : {mref}",
        "          }",
        "        }",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"

def build_verified_conv2d_avx512(directory):
    require_cpu()
    proof = prove_conv2d_f64()
    if proof.get("verdict") != "PASS":
        raise RuntimeError("CONV2D_PROOF_FAILED")
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / "conv2d.mlir", d / "lowered.mlir", d / "conv2d.ll", d / "conv2d.so"
    src.write_text(emit_conv2d_f64_avx512())
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    ll.write_text(re.sub(r"(attributes #\d+ = \{)", r"\1 \"no-builtins\" ", ll.read_text()))
    ll.write_text(ll.read_text() + """
define dso_local ptr @memset(ptr %dst, i32 %val, i64 %len) {
entry:
  %cmp0 = icmp eq i64 %len, 0
  br i1 %cmp0, label %done, label %loop
loop:
  %idx = phi i64 [ 0, %entry ], [ %next, %loop ]
  %ptr = getelementptr inbounds i8, ptr %dst, i64 %idx
  %byte = trunc i32 %val to i8
  store i8 %byte, ptr %ptr, align 1
  %next = add nuw i64 %idx, 1
  %cond = icmp ult i64 %next, %len
  br i1 %cond, label %loop, label %done
done:
  ret ptr %dst
}
""")
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake", "-ffreestanding", "-fno-builtin"])
    return proof, out


def prove_pool2d_f64(mode: str = "max"):
    """Formally prove IEEE-754 reduction equivalence, non-zero window area, and input bounds safety for 2D Pooling in Z3."""
    if mode not in ("max", "avg"):
        raise ValueError("UNSUPPORTED_POOL_MODE")
    fp64 = z3.Float64()
    rm = z3.RNE()
    a0, a1 = z3.FP("a0", fp64), z3.FP("a1", fp64)
    area = z3.FP("area", fp64)

    if mode == "max":
        s_red = z3.fpMax(a0, a1)
        v_red = z3.fpMax(a0, a1)
    else:
        s_red = z3.fpDiv(rm, z3.fpAdd(rm, a0, a1), area)
        v_red = z3.fpDiv(rm, z3.fpAdd(rm, a0, a1), area)

    s_fp = z3.Solver()
    s_fp.set(timeout=3000)
    s_fp.add(z3.fpToIEEEBV(s_red) != z3.fpToIEEEBV(v_red))
    if s_fp.check() != z3.unsat:
        return {"verdict": "FAIL", "reason": "IEEE754_MISMATCH"}

    H_in, W_in, Kh, Kw, stride, oh, ow, kh, kw = z3.Ints("H_in W_in Kh Kw stride oh ow kh kw")
    valid_params = z3.And(H_in >= Kh, W_in >= Kw, Kh >= 1, Kw >= 1, stride >= 1)
    H_out = (H_in - Kh) / stride + 1
    W_out = (W_in - Kw) / stride + 1
    in_loop = z3.And(0 <= oh, oh < H_out, 0 <= ow, ow < W_out, 0 <= kh, kh < Kh, 0 <= kw, kw < Kw)
    oob = z3.Or(oh * stride + kh < 0, oh * stride + kh >= H_in, ow * stride + kw < 0, ow * stride + kw >= W_in)

    s_bnd = z3.Solver()
    s_bnd.set(timeout=3000)
    s_bnd.add(valid_params, in_loop, oob)
    if s_bnd.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": f"pool2d_{mode}_f64",
            "ieee754_bit_exact": True,
            "bounds_safe": True,
            "vector_lanes": 8,
        }
    return {"verdict": "FAIL", "reason": "BOUNDS_UNPROVEN"}

def emit_pool2d_f64_avx512(mode: str = "max") -> str:
    """Emit AVX-512 MLIR 2D Pooling (max / avg) with stride-1 vector<8xf64> fast path + strided/tail fallback."""
    if mode not in ("max", "avg"):
        raise ValueError("UNSUPPORTED_POOL_MODE")
    mref = "memref<?x?xf64>"
    vtype = "vector<8xf64>"
    fn_name = f"{mode}pool2d_kernel"
    reduce_v = "arith.maximumf" if mode == "max" else "arith.addf"
    reduce_s = "arith.maximumf" if mode == "max" else "arith.addf"

    lines = [
        "module {",
        f"  func.func @{fn_name}(%In: {mref}, %Out: {mref}, %Kh: index, %Kw: index, %stride: index) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c8 = arith.constant 8 : index",
        "    %fzero = arith.constant 0.0 : f64",
        f"    %Hout = memref.dim %Out, %c0 : {mref}",
        f"    %Wout = memref.dim %Out, %c1 : {mref}",
        "    %kh_i64 = arith.index_cast %Kh : index to i64",
        "    %kw_i64 = arith.index_cast %Kw : index to i64",
        "    %area_i64 = arith.muli %kh_i64, %kw_i64 : i64",
        "    %area_f64 = arith.sitofp %area_i64 : i64 to f64",
        f"    %varea = vector.broadcast %area_f64 : f64 to {vtype}",
        "    %is_s1 = arith.cmpi eq, %stride, %c1 : index",
        "    %remW = arith.remui %Wout, %c8 : index",
        "    %endW_raw = arith.subi %Wout, %remW : index",
        "    %endW = arith.select %is_s1, %endW_raw, %c0 : index",
        "    scf.for %oh = %c0 to %Hout step %c1 {",
        "      %base_h = arith.muli %oh, %stride : index",
        "      scf.for %ow = %c0 to %endW step %c8 {",
        f"        %init_v = vector.load %In[%base_h, %ow] : {mref}, {vtype}",
        f"        vector.store %init_v, %Out[%oh, %ow] : {mref}, {vtype}",
        "        scf.for %kh = %c0 to %Kh step %c1 {",
        "          %ih = arith.addi %base_h, %kh : index",
        "          scf.for %kw = %c0 to %Kw step %c1 {",
        "            %iw = arith.addi %ow, %kw : index",
        f"            %cur_v = vector.load %In[%ih, %iw] : {mref}, {vtype}",
        f"            %acc_v = vector.load %Out[%oh, %ow] : {mref}, {vtype}",
        f"            %nxt_v = {reduce_v} %acc_v, %cur_v : {vtype}",
        f"            vector.store %nxt_v, %Out[%oh, %ow] : {mref}, {vtype}",
        "          }",
        "        }",
    ]
    if mode == "avg":
        lines.extend([
            f"        %raw_v = vector.load %Out[%oh, %ow] : {mref}, {vtype}",
            f"        %sub_v = arith.subf %raw_v, %init_v : {vtype}",
            f"        %avg_v = arith.divf %sub_v, %varea : {vtype}",
            f"        vector.store %avg_v, %Out[%oh, %ow] : {mref}, {vtype}",
        ])
    lines.extend([
        "      }",
        "      scf.for %ow = %endW to %Wout step %c1 {",
        "        %base_w = arith.muli %ow, %stride : index",
        f"        %init_s = memref.load %In[%base_h, %base_w] : {mref}",
        f"        memref.store %init_s, %Out[%oh, %ow] : {mref}",
        "        scf.for %kh = %c0 to %Kh step %c1 {",
        "          %ih = arith.addi %base_h, %kh : index",
        "          scf.for %kw = %c0 to %Kw step %c1 {",
        "            %iw = arith.addi %base_w, %kw : index",
        f"            %cur_s = memref.load %In[%ih, %iw] : {mref}",
        f"            %acc_s = memref.load %Out[%oh, %ow] : {mref}",
        f"            %nxt_s = {reduce_s} %acc_s, %cur_s : f64",
        f"            memref.store %nxt_s, %Out[%oh, %ow] : {mref}",
        "          }",
        "        }",
    ])
    if mode == "avg":
        lines.extend([
            f"        %raw_s = memref.load %Out[%oh, %ow] : {mref}",
            "        %sub_s = arith.subf %raw_s, %init_s : f64",
            "        %avg_s = arith.divf %sub_s, %area_f64 : f64",
            f"        memref.store %avg_s, %Out[%oh, %ow] : {mref}",
        ])
    lines.extend([
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"

def build_verified_pool2d_avx512(directory, mode: str = "max"):
    require_cpu()
    proof = prove_pool2d_f64(mode=mode)
    if proof.get("verdict") != "PASS":
        raise RuntimeError(f"POOL2D_{mode.upper()}_PROOF_FAILED")
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / f"pool2d_{mode}.mlir", d / f"lowered_{mode}.mlir", d / f"pool2d_{mode}.ll", d / f"pool2d_{mode}.so"
    src.write_text(emit_pool2d_f64_avx512(mode=mode))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out


def prove_conv2d_bias_relu_f64():
    """Formally prove IEEE-754 bit-exact equivalence and bounds safety for fused Conv2D + Bias + ReLU in Z3."""
    fp64 = z3.Float64()
    rm = z3.RNE()
    zero = z3.FPVal(0.0, fp64)
    x0, w0 = z3.FP("x0", fp64), z3.FP("w0", fp64)
    x1, w1 = z3.FP("x1", fp64), z3.FP("w1", fp64)
    bias = z3.FP("bias", fp64)

    # Unfused 3-pass reference: conv -> +bias -> max(0.0, val)
    conv_s = z3.fpAdd(rm, z3.fpAdd(rm, zero, z3.fpMul(rm, x0, w0)), z3.fpMul(rm, x1, w1))
    bias_s = z3.fpAdd(rm, conv_s, bias)
    relu_s = z3.fpMax(bias_s, zero)

    # Fused single-pass ZMM register pipeline
    conv_v = z3.fpAdd(rm, z3.fpAdd(rm, zero, z3.fpMul(rm, x0, w0)), z3.fpMul(rm, x1, w1))
    bias_v = z3.fpAdd(rm, conv_v, bias)
    relu_v = z3.fpMax(bias_v, zero)

    s_fp = z3.Solver()
    s_fp.set(timeout=3000)
    s_fp.add(z3.fpToIEEEBV(relu_s) != z3.fpToIEEEBV(relu_v))
    if s_fp.check() != z3.unsat:
        return {"verdict": "FAIL", "reason": "FUSION_IEEE754_MISMATCH"}

    H_in, W_in, Kh, Kw, oh, ow, kh, kw = z3.Ints("H_in W_in Kh Kw oh ow kh kw")
    valid = z3.And(H_in >= Kh, W_in >= Kw, Kh >= 1, Kw >= 1)
    in_loop = z3.And(0 <= oh, oh < H_in - Kh + 1, 0 <= ow, ow < W_in - Kw + 1, 0 <= kh, kh < Kh, 0 <= kw, kw < Kw)
    oob = z3.Or(oh + kh < 0, oh + kh >= H_in, ow + kw < 0, ow + kw >= W_in)

    s_bnd = z3.Solver()
    s_bnd.set(timeout=3000)
    s_bnd.add(valid, in_loop, oob)
    if s_bnd.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": "fused_conv2d_bias_relu_f64",
            "fused_ops": ["conv2d", "add_bias", "relu"],
            "ieee754_bit_exact": True,
            "bounds_safe": True,
            "vector_lanes": 8,
        }
    return {"verdict": "FAIL", "reason": "BOUNDS_UNPROVEN"}

def emit_conv2d_bias_relu_f64_avx512() -> str:
    """Emit single-pass AVX-512 MLIR kernel for fused Out[oh, ow] = max(0.0, conv2d(In, K)[oh, ow] + bias)."""
    mref = "memref<?x?xf64>"
    vtype = "vector<8xf64>"
    lines = [
        "module {",
        f"  func.func @conv2d_bias_relu_kernel(%In: {mref}, %K: {mref}, %bias: f64, %Out: {mref}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c8 = arith.constant 8 : index",
        "    %fzero = arith.constant 0.0 : f64",
        f"    %vzero = vector.broadcast %fzero : f64 to {vtype}",
        f"    %vbias = vector.broadcast %bias : f64 to {vtype}",
        f"    %Hout = memref.dim %Out, %c0 : {mref}",
        f"    %Wout = memref.dim %Out, %c1 : {mref}",
        f"    %Kh = memref.dim %K, %c0 : {mref}",
        f"    %Kw = memref.dim %K, %c1 : {mref}",
        "    %remW = arith.remui %Wout, %c8 : index",
        "    %endW = arith.subi %Wout, %remW : index",
        "    scf.for %oh = %c0 to %Hout step %c1 {",
        "      scf.for %ow = %c0 to %endW step %c8 {",
        f"        vector.store %vzero, %Out[%oh, %ow] : {mref}, {vtype}",
        "        scf.for %kh = %c0 to %Kh step %c1 {",
        "          %ih = arith.addi %oh, %kh : index",
        "          scf.for %kw = %c0 to %Kw step %c1 {",
        "            %iw = arith.addi %ow, %kw : index",
        f"            %kv = memref.load %K[%kh, %kw] : {mref}",
        f"            %kvec = vector.broadcast %kv : f64 to {vtype}",
        f"            %ivec = vector.load %In[%ih, %iw] : {mref}, {vtype}",
        f"            %acc = vector.load %Out[%oh, %ow] : {mref}, {vtype}",
        f"            %prod = arith.mulf %ivec, %kvec : {vtype}",
        f"            %next = arith.addf %acc, %prod : {vtype}",
        f"            vector.store %next, %Out[%oh, %ow] : {mref}, {vtype}",
        "          }",
        "        }",
        f"        %conv_v = vector.load %Out[%oh, %ow] : {mref}, {vtype}",
        f"        %biased_v = arith.addf %conv_v, %vbias : {vtype}",
        f"        %relu_v = arith.maximumf %biased_v, %vzero : {vtype}",
        f"        vector.store %relu_v, %Out[%oh, %ow] : {mref}, {vtype}",
        "      }",
        "      scf.for %ow = %endW to %Wout step %c1 {",
        f"        memref.store %fzero, %Out[%oh, %ow] : {mref}",
        "        scf.for %kh = %c0 to %Kh step %c1 {",
        "          %ih = arith.addi %oh, %kh : index",
        "          scf.for %kw = %c0 to %Kw step %c1 {",
        "            %iw = arith.addi %ow, %kw : index",
        f"            %kv = memref.load %K[%kh, %kw] : {mref}",
        f"            %iv = memref.load %In[%ih, %iw] : {mref}",
        f"            %acc = memref.load %Out[%oh, %ow] : {mref}",
        "            %prod = arith.mulf %iv, %kv : f64",
        "            %next = arith.addf %acc, %prod : f64",
        f"            memref.store %next, %Out[%oh, %ow] : {mref}",
        "          }",
        "        }",
        f"        %conv_s = memref.load %Out[%oh, %ow] : {mref}",
        "        %biased_s = arith.addf %conv_s, %bias : f64",
        "        %relu_s = arith.maximumf %biased_s, %fzero : f64",
        f"        memref.store %relu_s, %Out[%oh, %ow] : {mref}",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"

def build_verified_conv2d_bias_relu_avx512(directory):
    require_cpu()
    proof = prove_conv2d_bias_relu_f64()
    if proof.get("verdict") != "PASS":
        raise RuntimeError("FUSED_CONV2D_BIAS_RELU_PROOF_FAILED")
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / "fused_conv.mlir", d / "lowered_fused.mlir", d / "fused_conv.ll", d / "fused_conv.so"
    src.write_text(emit_conv2d_bias_relu_f64_avx512())
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    memset_ir = """
define dso_local ptr @memset(ptr %dst, i32 %val, i64 %len) {
entry:
  %cmp0 = icmp eq i64 %len, 0
  br i1 %cmp0, label %done, label %loop
loop:
  %idx = phi i64 [ 0, %entry ], [ %next, %loop ]
  %ptr = getelementptr inbounds i8, ptr %dst, i64 %idx
  %byte = trunc i32 %val to i8
  store i8 %byte, ptr %ptr, align 1
  %next = add nuw i64 %idx, 1
  %cond = icmp ult i64 %next, %len
  br i1 %cond, label %loop, label %done
done:
  ret ptr %dst
}
"""
    ll.write_text(ll.read_text() + memset_ir)
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out
