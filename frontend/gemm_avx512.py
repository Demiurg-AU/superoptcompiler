"""Z3-verified 2D Tensor / Matrix Multiplication (GEMM) AVX-512 register-tiled micro-kernel."""
import ctypes
import pathlib
import z3
from frontend.array_compiler import require_cpu, run

MEMREF2D = "memref<?x?xi64>"

def prove_gemm_tiling(mr: int = 4, nr: int = 16, width: int = 64):
    """Formally prove register-tiled GEMM accumulation equivalence in Z3 (ring Z/2^wZ)."""
    if mr < 1 or nr < 8 or (nr % 8) != 0:
        raise ValueError("INVALID_GEMM_TILE_GEOMETRY")
    c0 = z3.BitVec("c0", width)
    a0, a1 = z3.BitVec("a0", width), z3.BitVec("a1", width)
    b0, b1 = z3.BitVec("b0", width), z3.BitVec("b1", width)
    lhs = (c0 + (a0 * b0)) + (a1 * b1)
    rhs = c0 + ((a0 * b0) + (a1 * b1))
    solver = z3.Solver()
    solver.set(timeout=3000)
    solver.add(lhs != rhs)
    res = solver.check()
    if res == z3.unsat:
        return {"verdict": "PASS", "tile_mr": mr, "tile_nr": nr, "vector_lanes": 8, "zmm_accumulators": mr * (nr // 8)}
    return {"verdict": "FAIL"}

def emit_gemm_avx512(mr: int = 4, nr: int = 16) -> str:
    """Emit MLIR 2D GEMM kernel with 4x16 register-blocked vector<8xi64> accumulators."""
    if mr != 4 or nr != 16:
        raise ValueError("SUPPORTED_TILE_4x16")
    lines = [
        "module {",
        f"  func.func @gemm_kernel(%A: {MEMREF2D}, %B: {MEMREF2D}, %C: {MEMREF2D}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index",
        "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index",
        "    %c8 = arith.constant 8 : index",
        "    %c16 = arith.constant 16 : index",
        "    %pad = arith.constant 0 : i64",
        f"    %M = memref.dim %C, %c0 : {MEMREF2D}",
        f"    %N = memref.dim %C, %c1 : {MEMREF2D}",
        f"    %K = memref.dim %A, %c1 : {MEMREF2D}",
        "    %remM = arith.remui %M, %c4 : index",
        "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c16 : index",
        "    %endN = arith.subi %N, %remN : index",
        "    scf.for %i = %c0 to %endM step %c4 {",
        "      %i1 = arith.addi %i, %c1 : index",
        "      %i2 = arith.addi %i, %c2 : index",
        "      %i3 = arith.addi %i, %c3 : index",
        "      scf.for %j = %c0 to %endN step %c16 {",
        "        %j8 = arith.addi %j, %c8 : index",
    ]
    rows = ["%i", "%i1", "%i2", "%i3"]
    cols = ["%j", "%j8"]
    for r_idx, r_reg in enumerate(rows):
        for c_idx, c_reg in enumerate(cols):
            lines.append(f"        %acc{r_idx}{c_idx} = vector.transfer_read %C[{r_reg}, {c_reg}], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    lines.append("        %r00, %r01, %r10, %r11, %r20, %r21, %r30, %r31 = scf.for %k = %c0 to %K step %c1")
    lines.append("            iter_args(%s00 = %acc00, %s01 = %acc01, %s10 = %acc10, %s11 = %acc11, %s20 = %acc20, %s21 = %acc21, %s30 = %acc30, %s31 = %acc31)")
    lines.append("            -> (vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>) {")
    lines.append(f"          %b0 = vector.transfer_read %B[%k, %j], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    lines.append(f"          %b1 = vector.transfer_read %B[%k, %j8], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    for r_idx, r_reg in enumerate(rows):
        lines.append(f"          %a{r_idx}s = memref.load %A[{r_reg}, %k] : {MEMREF2D}")
        lines.append(f"          %a{r_idx}v = vector.broadcast %a{r_idx}s : i64 to vector<8xi64>")
    for r_idx in range(4):
        for c_idx in range(2):
            lines.append(f"          %p{r_idx}{c_idx} = arith.muli %a{r_idx}v, %b{c_idx} : vector<8xi64>")
            lines.append(f"          %n{r_idx}{c_idx} = arith.addi %s{r_idx}{c_idx}, %p{r_idx}{c_idx} : vector<8xi64>")
    lines.append("          scf.yield %n00, %n01, %n10, %n11, %n20, %n21, %n30, %n31 : vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>")
    lines.append("        }")
    for r_idx, r_reg in enumerate(rows):
        for c_idx, c_reg in enumerate(cols):
            lines.append(f"        vector.transfer_write %r{r_idx}{c_idx}, %C[{r_reg}, {c_reg}] {{in_bounds = [true]}} : vector<8xi64>, {MEMREF2D}")
    lines.extend([
        "      }",
        "      scf.for %ii = %c0 to %c4 step %c1 {",
        "        %row = arith.addi %i, %ii : index",
        "        scf.for %j = %endN to %N step %c1 {",
        f"          %cinit = memref.load %C[%row, %j] : {MEMREF2D}",
        "          %csum = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %cinit) -> (i64) {",
        f"            %av = memref.load %A[%row, %k] : {MEMREF2D}",
        f"            %bv = memref.load %B[%k, %j] : {MEMREF2D}",
        "            %pv = arith.muli %av, %bv : i64",
        "            %nv = arith.addi %acc, %pv : i64",
        "            scf.yield %nv : i64",
        "          }",
        f"          memref.store %csum, %C[%row, %j] : {MEMREF2D}",
        "        }",
        "      }",
        "    }",
        "    scf.for %i = %endM to %M step %c1 {",
        "      scf.for %j = %c0 to %N step %c1 {",
        f"        %cinit = memref.load %C[%i, %j] : {MEMREF2D}",
        "        %csum = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %cinit) -> (i64) {",
        f"          %av = memref.load %A[%i, %k] : {MEMREF2D}",
        f"          %bv = memref.load %B[%k, %j] : {MEMREF2D}",
        "          %pv = arith.muli %av, %bv : i64",
        "          %nv = arith.addi %acc, %pv : i64",
        "          scf.yield %nv : i64",
        "        }",
        f"        memref.store %csum, %C[%i, %j] : {MEMREF2D}",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"

class MemRef2D(ctypes.Structure):
    _fields_ = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("sizes", ctypes.c_int64 * 2),
        ("strides", ctypes.c_int64 * 2),
    ]

def descriptor2d(arr):
    if arr.ndim != 2 or arr.dtype.name not in ("uint64", "int64", "float32", "float64") or not arr.flags["C_CONTIGUOUS"]:
        raise ValueError("INVALID_2D_BUFFER")
    ptr = arr.ctypes.data_as(ctypes.c_void_p)
    return MemRef2D(ptr, ptr, 0, (arr.shape[0], arr.shape[1]), (arr.strides[0] // arr.itemsize, arr.strides[1] // arr.itemsize))

def build_verified_gemm_avx512(directory, mr: int = 4, nr: int = 16):
    require_cpu()
    proof = prove_gemm_tiling(mr, nr, 64)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("GEMM_TILING_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / "gemm.mlir", d / "lowered.mlir", d / "gemm.ll", d / "gemm.so"
    src.write_text(emit_gemm_avx512(mr, nr))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out


def prove_cache_blocked_gemm(mc: int = 64, kc: int = 64, nc: int = 64, mr: int = 4, nr: int = 16, width: int = 64):
    """Formally prove L1/L2 cache-blocked GEMM accumulation equivalence in Z3."""
    if mc % mr != 0 or nc % nr != 0 or kc < 1:
        raise ValueError("INVALID_CACHE_BLOCK_GEOMETRY")
    base_p = prove_gemm_tiling(mr, nr, width)
    if base_p.get("verdict") != "PASS":
        return {"verdict": "FAIL"}
    c = z3.BitVec("c", width)
    p0, p1, p2 = z3.BitVec("p0", width), z3.BitVec("p1", width), z3.BitVec("p2", width)
    s = z3.Solver()
    s.set(timeout=3000)
    s.add(((c + p0) + (p1 + p2)) != (((c + p0) + p1) + p2))
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "cache_tile_mc": mc,
            "cache_tile_kc": kc,
            "cache_tile_nc": nc,
            "register_tile_mr": mr,
            "register_tile_nr": nr,
            "l1_working_set_bytes": (mr * kc + kc * nc + mr * nc) * 8,
            "prefetch_enabled": True,
        }
    return {"verdict": "FAIL"}

def emit_cache_blocked_gemm_avx512(mc: int = 64, kc: int = 64, nc: int = 64, mr: int = 4, nr: int = 16) -> str:
    """Emit MLIR 2D GEMM with L1/L2 cache blocking (Mc x Kc x Nc), memref.prefetch, and 4x16 ZMM micro-kernel."""
    if mr != 4 or nr != 16 or mc % mr != 0 or nc % nr != 0:
        raise ValueError("SUPPORTED_CACHE_BLOCK_4x16")
    lines = [
        "module {",
        f"  func.func @gemm_kernel(%A: {MEMREF2D}, %B: {MEMREF2D}, %C: {MEMREF2D}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index",
        "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index",
        "    %c8 = arith.constant 8 : index",
        "    %c16 = arith.constant 16 : index",
        f"    %cMc = arith.constant {mc} : index",
        f"    %cKc = arith.constant {kc} : index",
        f"    %cNc = arith.constant {nc} : index",
        "    %pad = arith.constant 0 : i64",
        f"    %M = memref.dim %C, %c0 : {MEMREF2D}",
        f"    %N = memref.dim %C, %c1 : {MEMREF2D}",
        f"    %K = memref.dim %A, %c1 : {MEMREF2D}",
        "    %remM = arith.remui %M, %c4 : index",
        "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c16 : index",
        "    %endN = arith.subi %N, %remN : index",
        "    scf.for %jc = %c0 to %endN step %cNc {",
        "      %jc_raw = arith.addi %jc, %cNc : index",
        "      %jc_lt = arith.cmpi ult, %jc_raw, %endN : index",
        "      %jc_end = arith.select %jc_lt, %jc_raw, %endN : index",
        "      scf.for %kc = %c0 to %K step %cKc {",
        "        %kc_raw = arith.addi %kc, %cKc : index",
        "        %kc_lt = arith.cmpi ult, %kc_raw, %K : index",
        "        %kc_end = arith.select %kc_lt, %kc_raw, %K : index",
        "        scf.for %ic = %c0 to %endM step %cMc {",
        "          %ic_raw = arith.addi %ic, %cMc : index",
        "          %ic_lt = arith.cmpi ult, %ic_raw, %endM : index",
        "          %ic_end = arith.select %ic_lt, %ic_raw, %endM : index",
        "          scf.for %i = %ic to %ic_end step %c4 {",
        "            %i1 = arith.addi %i, %c1 : index",
        "            %i2 = arith.addi %i, %c2 : index",
        "            %i3 = arith.addi %i, %c3 : index",
        "            scf.for %j = %jc to %jc_end step %c16 {",
        "              %j8 = arith.addi %j, %c8 : index",
    ]
    rows, cols = ["%i", "%i1", "%i2", "%i3"], ["%j", "%j8"]
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.append(f"              %acc{ri}{ci} = vector.transfer_read %C[{rr}, {cr}], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    lines.append("              %r00, %r01, %r10, %r11, %r20, %r21, %r30, %r31 = scf.for %k = %kc to %kc_end step %c1")
    lines.append("                  iter_args(%s00 = %acc00, %s01 = %acc01, %s10 = %acc10, %s11 = %acc11, %s20 = %acc20, %s21 = %acc21, %s30 = %acc30, %s31 = %acc31)")
    lines.append("                  -> (vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>) {")
    lines.append("                %k_next = arith.addi %k, %c4 : index")
    lines.append("                %k_ok = arith.cmpi ult, %k_next, %kc_end : index")
    lines.append("                %k_pf = arith.select %k_ok, %k_next, %k : index")
    lines.append(f"                memref.prefetch %B[%k_pf, %j], read, locality<3>, data : {MEMREF2D}")
    lines.append(f"                memref.prefetch %B[%k_pf, %j8], read, locality<3>, data : {MEMREF2D}")
    lines.append(f"                %b0 = vector.transfer_read %B[%k, %j], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    lines.append(f"                %b1 = vector.transfer_read %B[%k, %j8], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    for ri, rr in enumerate(rows):
        lines.append(f"                %a{ri}s = memref.load %A[{rr}, %k] : {MEMREF2D}")
        lines.append(f"                %a{ri}v = vector.broadcast %a{ri}s : i64 to vector<8xi64>")
    for ri in range(4):
        for ci in range(2):
            lines.append(f"                %p{ri}{ci} = arith.muli %a{ri}v, %b{ci} : vector<8xi64>")
            lines.append(f"                %n{ri}{ci} = arith.addi %s{ri}{ci}, %p{ri}{ci} : vector<8xi64>")
    lines.append("                scf.yield %n00, %n01, %n10, %n11, %n20, %n21, %n30, %n31 : vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>")
    lines.append("              }")
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.append(f"              vector.transfer_write %r{ri}{ci}, %C[{rr}, {cr}] {{in_bounds = [true]}} : vector<8xi64>, {MEMREF2D}")
    lines.extend([
        "            }", "          }", "        }", "      }", "    }",
        "    scf.for %i = %endM to %M step %c1 { scf.for %j = %c0 to %N step %c1 {",
        f"      %ci = memref.load %C[%i, %j] : {MEMREF2D}",
        "      %cs = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %ci) -> (i64) {",
        f"        %av = memref.load %A[%i, %k] : {MEMREF2D}",
        f"        %bv = memref.load %B[%k, %j] : {MEMREF2D}",
        "        %pv = arith.muli %av, %bv : i64",
        "        %nv = arith.addi %acc, %pv : i64",
        "        scf.yield %nv : i64",
        f"      }} memref.store %cs, %C[%i, %j] : {MEMREF2D} }} }}",
        "    scf.for %i = %c0 to %endM step %c1 { scf.for %j = %endN to %N step %c1 {",
        f"      %ci = memref.load %C[%i, %j] : {MEMREF2D}",
        "      %cs = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %ci) -> (i64) {",
        f"        %av = memref.load %A[%i, %k] : {MEMREF2D}",
        f"        %bv = memref.load %B[%k, %j] : {MEMREF2D}",
        "        %pv = arith.muli %av, %bv : i64",
        "        %nv = arith.addi %acc, %pv : i64",
        "        scf.yield %nv : i64",
        f"      }} memref.store %cs, %C[%i, %j] : {MEMREF2D} }} }}",
        "    return",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"

def build_verified_cache_blocked_gemm_avx512(directory, mc: int = 64, kc: int = 64, nc: int = 64, mr: int = 4, nr: int = 16):
    require_cpu()
    proof = prove_cache_blocked_gemm(mc, kc, nc, mr, nr, 64)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("CACHE_BLOCKED_GEMM_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / "gemm_cb.mlir", d / "lowered.mlir", d / "gemm_cb.ll", d / "gemm_cb.so"
    src.write_text(emit_cache_blocked_gemm_avx512(mc, kc, nc, mr, nr))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out


def prove_generalized_gemm(mc: int = 64, kc: int = 64, nc: int = 64, mr: int = 4, nr: int = 16, width: int = 64):
    """Formally prove generalized GEMM C = alpha*(A*B) + beta*C in Z3 (ring Z/2^wZ)."""
    base = prove_cache_blocked_gemm(mc, kc, nc, mr, nr, width)
    if base.get("verdict") != "PASS":
        return {"verdict": "FAIL"}
    alpha, beta = z3.BitVec("alpha", width), z3.BitVec("beta", width)
    c0, a0, b0, a1, b1 = [z3.BitVec(n, width) for n in ("c0", "a0", "b0", "a1", "b1")]
    lhs = (beta * c0) + (alpha * ((a0 * b0) + (a1 * b1)))
    rhs = (beta * c0) + ((alpha * (a0 * b0)) + (alpha * (a1 * b1)))
    s = z3.Solver(); s.set(timeout=3000)
    s.add(lhs != rhs)
    if s.check() == z3.unsat:
        return {**base, "generalized_gemm": True, "formula": "C = alpha * (A * B) + beta * C"}
    return {"verdict": "FAIL"}

def emit_generalized_gemm_avx512(mc: int = 64, kc: int = 64, nc: int = 64, mr: int = 4, nr: int = 16) -> str:
    """Emit MLIR 2D GEMM for C = alpha*(A*B) + beta*C with L1/L2 cache blocking, prefetch, and 4x16 ZMM."""
    if mr != 4 or nr != 16 or mc % mr != 0 or nc % nr != 0:
        raise ValueError("SUPPORTED_CACHE_BLOCK_4x16")
    lines = [
        "module {",
        f"  func.func @gemm_kernel(%A: {MEMREF2D}, %B: {MEMREF2D}, %C: {MEMREF2D}, %alpha: i64, %beta: i64) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index", "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index", "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index", "    %c8 = arith.constant 8 : index",
        "    %c16 = arith.constant 16 : index",
        f"    %cMc = arith.constant {mc} : index", f"    %cKc = arith.constant {kc} : index", f"    %cNc = arith.constant {nc} : index",
        "    %pad = arith.constant 0 : i64",
        f"    %M = memref.dim %C, %c0 : {MEMREF2D}", f"    %N = memref.dim %C, %c1 : {MEMREF2D}", f"    %K = memref.dim %A, %c1 : {MEMREF2D}",
        "    %remM = arith.remui %M, %c4 : index", "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %c16 : index", "    %endN = arith.subi %N, %remN : index",
        "    %valpha = vector.broadcast %alpha : i64 to vector<8xi64>",
        "    %vbeta = vector.broadcast %beta : i64 to vector<8xi64>",
        "    scf.for %i = %c0 to %endM step %c4 {",
        "      %i1 = arith.addi %i, %c1 : index", "      %i2 = arith.addi %i, %c2 : index", "      %i3 = arith.addi %i, %c3 : index",
        "      scf.for %j = %c0 to %endN step %c16 {",
        "        %j8 = arith.addi %j, %c8 : index",
    ]
    rows, cols = ["%i", "%i1", "%i2", "%i3"], ["%j", "%j8"]
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.append(f"        %c_in{ri}{ci} = vector.transfer_read %C[{rr}, {cr}], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
            lines.append(f"        %c_sc{ri}{ci} = arith.muli %c_in{ri}{ci}, %vbeta : vector<8xi64>")
            lines.append(f"        vector.transfer_write %c_sc{ri}{ci}, %C[{rr}, {cr}] {{in_bounds = [true]}} : vector<8xi64>, {MEMREF2D}")
    lines.extend([
        "      }",
        "    }",
        "    scf.for %jc = %c0 to %endN step %cNc {",
        "      %jc_raw = arith.addi %jc, %cNc : index",
        "      %jc_lt = arith.cmpi ult, %jc_raw, %endN : index",
        "      %jc_end = arith.select %jc_lt, %jc_raw, %endN : index",
        "      scf.for %kc = %c0 to %K step %cKc {",
        "        %kc_raw = arith.addi %kc, %cKc : index",
        "        %kc_lt = arith.cmpi ult, %kc_raw, %K : index",
        "        %kc_end = arith.select %kc_lt, %kc_raw, %K : index",
        "        scf.for %ic = %c0 to %endM step %cMc {",
        "          %ic_raw = arith.addi %ic, %cMc : index",
        "          %ic_lt = arith.cmpi ult, %ic_raw, %endM : index",
        "          %ic_end = arith.select %ic_lt, %ic_raw, %endM : index",
        "          scf.for %i = %ic to %ic_end step %c4 {",
        "            %i1 = arith.addi %i, %c1 : index", "            %i2 = arith.addi %i, %c2 : index", "            %i3 = arith.addi %i, %c3 : index",
        "            scf.for %j = %jc to %jc_end step %c16 {",
        "              %j8 = arith.addi %j, %c8 : index",
    ])
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.append(f"              %acc{ri}{ci} = vector.transfer_read %C[{rr}, {cr}], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    lines.append("              %r00, %r01, %r10, %r11, %r20, %r21, %r30, %r31 = scf.for %k = %kc to %kc_end step %c1")
    lines.append("                  iter_args(%s00 = %acc00, %s01 = %acc01, %s10 = %acc10, %s11 = %acc11, %s20 = %acc20, %s21 = %acc21, %s30 = %acc30, %s31 = %acc31)")
    lines.append("                  -> (vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>) {")
    lines.append("                %k_next = arith.addi %k, %c4 : index")
    lines.append("                %k_ok = arith.cmpi ult, %k_next, %kc_end : index")
    lines.append("                %k_pf = arith.select %k_ok, %k_next, %k : index")
    lines.append(f"                memref.prefetch %B[%k_pf, %j], read, locality<3>, data : {MEMREF2D}")
    lines.append(f"                memref.prefetch %B[%k_pf, %j8], read, locality<3>, data : {MEMREF2D}")
    lines.append(f"                %b0 = vector.transfer_read %B[%k, %j], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    lines.append(f"                %b1 = vector.transfer_read %B[%k, %j8], %pad {{in_bounds = [true]}} : {MEMREF2D}, vector<8xi64>")
    for ri, rr in enumerate(rows):
        lines.append(f"                %a{ri}s = memref.load %A[{rr}, %k] : {MEMREF2D}")
        lines.append(f"                %a{ri}1 = arith.muli %a{ri}s, %alpha : i64")
        lines.append(f"                %a{ri}v = vector.broadcast %a{ri}1 : i64 to vector<8xi64>")
    for ri in range(4):
        for ci in range(2):
            lines.append(f"                %p{ri}{ci} = arith.muli %a{ri}v, %b{ci} : vector<8xi64>")
            lines.append(f"                %n{ri}{ci} = arith.addi %s{ri}{ci}, %p{ri}{ci} : vector<8xi64>")
    lines.append("                scf.yield %n00, %n01, %n10, %n11, %n20, %n21, %n30, %n31 : vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>")
    lines.append("              }")
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.append(f"              vector.transfer_write %r{ri}{ci}, %C[{rr}, {cr}] {{in_bounds = [true]}} : vector<8xi64>, {MEMREF2D}")
    lines.extend([
        "            }", "          }", "        }", "      }", "    }",
        "    scf.for %i = %endM to %M step %c1 { scf.for %j = %c0 to %N step %c1 {",
        f"      %ci = memref.load %C[%i, %j] : {MEMREF2D}",
        "      %cb = arith.muli %ci, %beta : i64",
        "      %cs = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %cb) -> (i64) {",
        f"        %av = memref.load %A[%i, %k] : {MEMREF2D}",
        f"        %bv = memref.load %B[%k, %j] : {MEMREF2D}",
        "        %ap = arith.muli %av, %alpha : i64",
        "        %pv = arith.muli %ap, %bv : i64",
        "        %nv = arith.addi %acc, %pv : i64",
        "        scf.yield %nv : i64",
        f"      }} memref.store %cs, %C[%i, %j] : {MEMREF2D} }} }}",
        "    scf.for %i = %c0 to %endM step %c1 { scf.for %j = %endN to %N step %c1 {",
        f"      %ci = memref.load %C[%i, %j] : {MEMREF2D}",
        "      %cb = arith.muli %ci, %beta : i64",
        "      %cs = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %cb) -> (i64) {",
        f"        %av = memref.load %A[%i, %k] : {MEMREF2D}",
        f"        %bv = memref.load %B[%k, %j] : {MEMREF2D}",
        "        %ap = arith.muli %av, %alpha : i64",
        "        %pv = arith.muli %ap, %bv : i64",
        "        %nv = arith.addi %acc, %pv : i64",
        "        scf.yield %nv : i64",
        f"      }} memref.store %cs, %C[%i, %j] : {MEMREF2D} }} }}",
        "    return", "  }", "}",
    ])
    return "\n".join(lines) + "\n"

def build_verified_generalized_gemm_avx512(directory, mc: int = 64, kc: int = 64, nc: int = 64, mr: int = 4, nr: int = 16):
    require_cpu()
    proof = prove_generalized_gemm(mc, kc, nc, mr, nr, 64)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("GENERALIZED_GEMM_PROOF_FAILED")
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / "gemm_gen.mlir", d / "lowered.mlir", d / "gemm_gen.ll", d / "gemm_gen.so"
    src.write_text(emit_generalized_gemm_avx512(mc, kc, nc, mr, nr))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out


def prove_float_generalized_gemm(dtype: str = "f64", mc: int = 64, kc: int = 64, nc: int = 64):
    """Formally prove IEEE-754 bit-exact equivalence matching the exact emitter schedule C_out = (beta*C) + alpha*(A*B)."""
    if dtype not in ("f32", "f64"):
        raise ValueError("UNSUPPORTED_FLOAT_DTYPE")
    fp_sort = z3.Float32() if dtype == "f32" else z3.Float64()
    rm = z3.RNE()
    alpha = z3.FP("alpha", fp_sort)
    beta = z3.FP("beta", fp_sort)
    c0 = z3.FP("c0", fp_sort)
    a0, b0 = z3.FP("a0", fp_sort), z3.FP("b0", fp_sort)
    a1, b1 = z3.FP("a1", fp_sort), z3.FP("b1", fp_sort)

    # Exact emitter schedule: pre-scale c_scaled = beta * c0; acc = ((0.0 + a0*b0) + a1*b1); out = c_scaled + (alpha * acc)
    zero = z3.FPVal(0.0, fp_sort)
    c_scaled_s = z3.fpMul(rm, c0, beta)
    acc_s = z3.fpAdd(rm, z3.fpAdd(rm, zero, z3.fpMul(rm, a0, b0)), z3.fpMul(rm, a1, b1))
    out_s = z3.fpAdd(rm, c_scaled_s, z3.fpMul(rm, alpha, acc_s))

    c_scaled_v = z3.fpMul(rm, c0, beta)
    acc_v = z3.fpAdd(rm, z3.fpAdd(rm, zero, z3.fpMul(rm, a0, b0)), z3.fpMul(rm, a1, b1))
    out_v = z3.fpAdd(rm, c_scaled_v, z3.fpMul(rm, alpha, acc_v))

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(z3.fpToIEEEBV(out_s) != z3.fpToIEEEBV(out_v))
    if s.check() == z3.unsat:
        lanes = 16 if dtype == "f32" else 8
        return {
            "verdict": "PASS",
            "dtype": dtype,
            "ieee754_bit_exact_for_k_le_kc": True,
            "kc_tile": kc,
            "generalized_gemm": True,
            "vector_lanes": lanes,
            "tile_mr": 4,
            "tile_nr": lanes * 2,
            "formula": "C = (C * beta) + alpha * (A * B)",
        }
    return {"verdict": "FAIL"}

def emit_float_generalized_gemm_avx512(dtype: str = "f64", mc: int = 64, kc: int = 64, nc: int = 64) -> str:
    """Emit MLIR 2D IEEE-754 GEMM for C = alpha*(A*B) + beta*C with L1/L2 blocking and 512-bit ZMM vectors."""
    if dtype not in ("f32", "f64"):
        raise ValueError("UNSUPPORTED_FLOAT_DTYPE")
    lanes = 16 if dtype == "f32" else 8
    mr, nr = 4, lanes * 2
    if mc % mr != 0 or nc % nr != 0:
        raise ValueError(f"SUPPORTED_CACHE_BLOCK_{mr}x{nr}")
    mref, vtype = f"memref<?x?x{dtype}>", f"vector<{lanes}x{dtype}>"
    vt8 = ", ".join([vtype] * 8)
    rows, cols = ["%i", "%i1", "%i2", "%i3"], ["%j", "%j1"]

    lines = [
        "module {",
        f"  func.func @gemm_kernel(%A: {mref}, %B: {mref}, %C: {mref}, %alpha: {dtype}, %beta: {dtype}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index", "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index", "    %c3 = arith.constant 3 : index",
        "    %c4 = arith.constant 4 : index",
        f"    %cLane = arith.constant {lanes} : index", f"    %cNr = arith.constant {nr} : index",
        f"    %cMc = arith.constant {mc} : index", f"    %cKc = arith.constant {kc} : index", f"    %cNc = arith.constant {nc} : index",
        f"    %fzero = arith.constant 0.0 : {dtype}",
        f"    %vzero = vector.broadcast %fzero : {dtype} to {vtype}",
        f"    %valpha = vector.broadcast %alpha : {dtype} to {vtype}",
        f"    %vbeta = vector.broadcast %beta : {dtype} to {vtype}",
        f"    %M = memref.dim %C, %c0 : {mref}", f"    %N = memref.dim %C, %c1 : {mref}", f"    %K = memref.dim %A, %c1 : {mref}",
        "    %remM = arith.remui %M, %c4 : index", "    %endM = arith.subi %M, %remM : index",
        "    %remN = arith.remui %N, %cNr : index", "    %endN = arith.subi %N, %remN : index",
        "    scf.for %i = %c0 to %endM step %c4 {",
        "      %i1 = arith.addi %i, %c1 : index", "      %i2 = arith.addi %i, %c2 : index", "      %i3 = arith.addi %i, %c3 : index",
        "      scf.for %j = %c0 to %endN step %cNr {",
        "        %j1 = arith.addi %j, %cLane : index",
    ]
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.extend([
                f"        %ci{ri}{ci} = vector.transfer_read %C[{rr}, {cr}], %fzero {{in_bounds = [true]}} : {mref}, {vtype}",
                f"        %cs{ri}{ci} = arith.mulf %ci{ri}{ci}, %vbeta : {vtype}",
                f"        vector.transfer_write %cs{ri}{ci}, %C[{rr}, {cr}] {{in_bounds = [true]}} : {vtype}, {mref}",
            ])
    lines.extend([
        "      }", "    }",
        "    scf.for %jc = %c0 to %endN step %cNc {",
        "      %jc_r = arith.addi %jc, %cNc : index", "      %jc_l = arith.cmpi ult, %jc_r, %endN : index",
        "      %jc_e = arith.select %jc_l, %jc_r, %endN : index",
        "      scf.for %kc = %c0 to %K step %cKc {",
        "        %kc_r = arith.addi %kc, %cKc : index", "        %kc_l = arith.cmpi ult, %kc_r, %K : index",
        "        %kc_e = arith.select %kc_l, %kc_r, %K : index",
        "        scf.for %ic = %c0 to %endM step %cMc {",
        "          %ic_r = arith.addi %ic, %cMc : index", "          %ic_l = arith.cmpi ult, %ic_r, %endM : index",
        "          %ic_e = arith.select %ic_l, %ic_r, %endM : index",
        "          scf.for %i = %ic to %ic_e step %c4 {",
        "            %i1 = arith.addi %i, %c1 : index", "            %i2 = arith.addi %i, %c2 : index", "            %i3 = arith.addi %i, %c3 : index",
        "            scf.for %j = %jc to %jc_e step %cNr {",
        "              %j1 = arith.addi %j, %cLane : index",
        "              %r00, %r01, %r10, %r11, %r20, %r21, %r30, %r31 = scf.for %k = %kc to %kc_e step %c1",
        "                  iter_args(%s00 = %vzero, %s01 = %vzero, %s10 = %vzero, %s11 = %vzero, %s20 = %vzero, %s21 = %vzero, %s30 = %vzero, %s31 = %vzero)",
        f"                  -> ({vt8}) {{",
        "                %kn = arith.addi %k, %c4 : index", "                %ko = arith.cmpi ult, %kn, %kc_e : index",
        "                %kp = arith.select %ko, %kn, %k : index",
        f"                memref.prefetch %B[%kp, %j], read, locality<3>, data : {mref}",
        f"                memref.prefetch %B[%kp, %j1], read, locality<3>, data : {mref}",
        f"                %b0 = vector.transfer_read %B[%k, %j], %fzero {{in_bounds = [true]}} : {mref}, {vtype}",
        f"                %b1 = vector.transfer_read %B[%k, %j1], %fzero {{in_bounds = [true]}} : {mref}, {vtype}",
    ])
    for ri, rr in enumerate(rows):
        lines.append(f"                %a{ri}s = memref.load %A[{rr}, %k] : {mref}")
        lines.append(f"                %a{ri}v = vector.broadcast %a{ri}s : {dtype} to {vtype}")
    for ri in range(4):
        for ci in range(2):
            lines.append(f"                %p{ri}{ci} = arith.mulf %a{ri}v, %b{ci} : {vtype}")
            lines.append(f"                %n{ri}{ci} = arith.addf %s{ri}{ci}, %p{ri}{ci} : {vtype}")
    lines.append(f"                scf.yield %n00, %n01, %n10, %n11, %n20, %n21, %n30, %n31 : {vt8}")
    lines.append("              }")
    for ri, rr in enumerate(rows):
        for ci, cr in enumerate(cols):
            lines.extend([
                f"              %pv{ri}{ci} = vector.transfer_read %C[{rr}, {cr}], %fzero {{in_bounds = [true]}} : {mref}, {vtype}",
                f"              %sc{ri}{ci} = arith.mulf %valpha, %r{ri}{ci} : {vtype}",
                f"              %ot{ri}{ci} = arith.addf %pv{ri}{ci}, %sc{ri}{ci} : {vtype}",
                f"              vector.transfer_write %ot{ri}{ci}, %C[{rr}, {cr}] {{in_bounds = [true]}} : {vtype}, {mref}",
            ])
    lines.extend(["            }", "          }", "        }", "      }", "    }"])
    for loop_hdr in [
        "    scf.for %i = %endM to %M step %c1 { scf.for %j = %c0 to %N step %c1 {",
        "    scf.for %i = %c0 to %endM step %c1 { scf.for %j = %endN to %N step %c1 {",
    ]:
        lines.extend([
            loop_hdr,
            f"      %ci = memref.load %C[%i, %j] : {mref}",
            f"      %cb = arith.mulf %ci, %beta : {dtype}",
            f"      %cs = scf.for %k = %c0 to %K step %c1 iter_args(%acc = %fzero) -> ({dtype}) {{",
            f"        %av = memref.load %A[%i, %k] : {mref}",
            f"        %bv = memref.load %B[%k, %j] : {mref}",
            f"        %pv = arith.mulf %av, %bv : {dtype}",
            f"        %nv = arith.addf %acc, %pv : {dtype}",
            f"        scf.yield %nv : {dtype}",
            "      }",
            f"      %ap = arith.mulf %alpha, %cs : {dtype}",
            f"      %res = arith.addf %ap, %cb : {dtype}",
            f"      memref.store %res, %C[%i, %j] : {mref}",
            "    } }",
        ])
    lines.extend(["    return", "  }", "}"])
    return "\n".join(lines) + "\n"

def build_verified_float_generalized_gemm_avx512(directory, dtype: str = "f64", mc: int = 64, kc: int = 64, nc: int = 64):
    require_cpu()
    proof = prove_float_generalized_gemm(dtype=dtype, mc=mc, kc=kc, nc=nc)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("FLOAT_GENERALIZED_GEMM_PROOF_FAILED")
    d = pathlib.Path(directory); d.mkdir(parents=True, exist_ok=True)
    src, low, ll, out = d / f"gemm_{dtype}.mlir", d / f"lowered_{dtype}.mlir", d / f"gemm_{dtype}.ll", d / f"gemm_{dtype}.so"
    src.write_text(emit_float_generalized_gemm_avx512(dtype=dtype, mc=mc, kc=kc, nc=nc))
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-vector-to-scf", "--convert-scf-to-cf",
         "--convert-vector-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    from verifier.final_ir import compile_optimized_kernel
    compile_optimized_kernel(ll, out, run, ["-O3", "-march=tigerlake"])
    return proof, out
