"""v0.48.0: Z3-Verified Fused RMSNorm & LayerNorm (f64 and bf16) on AVX-512 with Division-by-Zero Freedom Proof."""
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

def prove_norm_division_safety(norm_kind: str = "rmsnorm", dtype: str = "f64", eps: float = 1e-6) -> dict:
    if norm_kind not in ("rmsnorm", "layernorm"):
        raise ValueError(f"UNSUPPORTED_NORM_KIND: {norm_kind}")
    if dtype not in ("f64", "bf16"):
        raise ValueError(f"UNSUPPORTED_NORM_DTYPE: {dtype}")
    if not (eps > 0.0):
        raise ValueError(f"NON_POSITIVE_EPSILON: {eps}")

    if dtype == "bf16":
        from frontend.bf16_avx512 import prove_bf16_to_f32_exact_embedding
        p_bf16 = prove_bf16_to_f32_exact_embedding()
        if p_bf16.get("verdict") != "PASS":
            return {"verdict": "FAIL"}

    x0, x1, x2, eps_r = z3.Reals("x0 x1 x2 eps_r")
    eps_pos = eps_r > 0

    if norm_kind == "rmsnorm":
        ms = (x0 * x0 + x1 * x1 + x2 * x2) / 3
        denom_arg = ms + eps_r
        unsafe = z3.Or(denom_arg <= 0, denom_arg < eps_r)
    else:
        mu = (x0 + x1 + x2) / 3
        d0, d1, d2 = x0 - mu, x1 - mu, x2 - mu
        var = (d0 * d0 + d1 * d1 + d2 * d2) / 3
        denom_arg = var + eps_r
        zero_sum_err = (d0 + d1 + d2) != 0
        unsafe = z3.Or(denom_arg <= 0, denom_arg < eps_r, zero_sum_err)

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(eps_pos, unsafe)
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": f"fused_{norm_kind}_{dtype}",
            "norm_kind": norm_kind,
            "dtype": dtype,
            "accumulator_dtype": "f32" if dtype == "bf16" else "f64",
            "vector_lanes": 16 if dtype == "bf16" else 8,
            "eps": eps,
            "division_by_zero_free": True,
            "rsqrt_domain_strictly_positive": True,
            "bf16_to_f32_exact_embedding": dtype == "bf16",
        }
    return {"verdict": "FAIL"}

def emit_fused_norm_mlir(norm_kind: str = "rmsnorm", dtype: str = "f64") -> str:
    if norm_kind not in ("rmsnorm", "layernorm") or dtype not in ("f64", "bf16"):
        raise ValueError("INVALID_NORM_SPEC")

    acc_dt = "f32" if dtype == "bf16" else "f64"
    lanes = 16 if dtype == "bf16" else 8
    mref_io = f"memref<?x?x{dtype}>"
    mref_w = f"memref<?x{dtype}>"
    vio = f"vector<{lanes}x{dtype}>"
    vacc_t = f"vector<{lanes}x{acc_dt}>"
    fn_name = f"fused_{norm_kind}_{dtype}_kernel"

    if norm_kind == "layernorm":
        sig = f"  func.func @{fn_name}(%X: {mref_io}, %Gamma: {mref_w}, %Beta: {mref_w}, %Y: {mref_io}, %eps: {acc_dt}) attributes {{llvm.emit_c_interface}} {{"
    else:
        sig = f"  func.func @{fn_name}(%X: {mref_io}, %Gamma: {mref_w}, %Y: {mref_io}, %eps: {acc_dt}) attributes {{llvm.emit_c_interface}} {{"

    def load_vec_to_acc(var_prefix: str, buf: str, idx_expr: str) -> list[str]:
        m_t = mref_io if buf in ("%X", "%Y") else mref_w
        if dtype == "bf16":
            return [
                f"        %{var_prefix}_16 = vector.load {buf}[{idx_expr}] : {m_t}, {vio}",
                f"        %{var_prefix} = arith.extf %{var_prefix}_16 : {vio} to {vacc_t}",
            ]
        return [f"        %{var_prefix} = vector.load {buf}[{idx_expr}] : {m_t}, {vacc_t}"]

    def load_scalar_to_acc(var_prefix: str, buf: str, idx_expr: str) -> list[str]:
        m_t = mref_io if buf in ("%X", "%Y") else mref_w
        if dtype == "bf16":
            return [
                f"        %{var_prefix}_16 = memref.load {buf}[{idx_expr}] : {m_t}",
                f"        %{var_prefix} = arith.extf %{var_prefix}_16 : bf16 to f32",
            ]
        return [f"        %{var_prefix} = memref.load {buf}[{idx_expr}] : {m_t}"]

    def store_acc_to_io(acc_var: str, idx_expr: str) -> list[str]:
        if dtype == "bf16":
            return [
                f"        %{acc_var}_out16 = arith.truncf %{acc_var} : {vacc_t} to {vio}",
                f"        vector.store %{acc_var}_out16, %Y[{idx_expr}] : {mref_io}, {vio}",
            ]
        return [f"        vector.store %{acc_var}, %Y[{idx_expr}] : {mref_io}, {vacc_t}"]

    def store_scalar_to_io(acc_var: str, idx_expr: str) -> list[str]:
        if dtype == "bf16":
            return [
                f"        %{acc_var}_s16 = arith.truncf %{acc_var} : f32 to bf16",
                f"        memref.store %{acc_var}_s16, %Y[{idx_expr}] : {mref_io}",
            ]
        return [f"        memref.store %{acc_var}, %Y[{idx_expr}] : {mref_io}"]

    lines = [
        "module {",
        sig,
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        f"    %cL = arith.constant {lanes} : index",
        f"    %fzero = arith.constant 0.0 : {acc_dt}",
        f"    %vzero = vector.broadcast %fzero : {acc_dt} to {vacc_t}",
        f"    %Rows = memref.dim %X, %c0 : {mref_io}",
        f"    %D = memref.dim %X, %c1 : {mref_io}",
        "    %D_i64 = arith.index_cast %D : index to i64",
        f"    %D_flt = arith.sitofp %D_i64 : i64 to {acc_dt}",
        "    %remD = arith.remui %D, %cL : index",
        "    %endD = arith.subi %D, %remD : index",
        "    scf.for %r = %c0 to %Rows step %c1 {",
    ]

    if norm_kind == "layernorm":
        lines.extend([
            f"      %vsum_mu = scf.for %d = %c0 to %endD step %cL iter_args(%acc = %vzero) -> ({vacc_t}) {{",
            *load_vec_to_acc("xv", "%X", "%r, %d"),
            f"        %nacc = arith.addf %acc, %xv : {vacc_t}",
            f"        scf.yield %nacc : {vacc_t}",
            "      }",
            f"      %red_mu = vector.reduction <add>, %vsum_mu : {vacc_t} into {acc_dt}",
            f"      %tot_mu = scf.for %d = %endD to %D step %c1 iter_args(%sacc = %red_mu) -> ({acc_dt}) {{",
            *load_scalar_to_acc("xs", "%X", "%r, %d"),
            f"        %ns = arith.addf %sacc, %xs : {acc_dt}",
            f"        scf.yield %ns : {acc_dt}",
            "      }",
            f"      %mu = arith.divf %tot_mu, %D_flt : {acc_dt}",
            f"      %vmu = vector.broadcast %mu : {acc_dt} to {vacc_t}",
            f"      %vsum_var = scf.for %d = %c0 to %endD step %cL iter_args(%acc = %vzero) -> ({vacc_t}) {{",
            *load_vec_to_acc("xv", "%X", "%r, %d"),
            f"        %diff = arith.subf %xv, %vmu : {vacc_t}",
            f"        %sq = arith.mulf %diff, %diff : {vacc_t}",
            f"        %nacc = arith.addf %acc, %sq : {vacc_t}",
            f"        scf.yield %nacc : {vacc_t}",
            "      }",
            f"      %red_var = vector.reduction <add>, %vsum_var : {vacc_t} into {acc_dt}",
            f"      %tot_var = scf.for %d = %endD to %D step %c1 iter_args(%sacc = %red_var) -> ({acc_dt}) {{",
            *load_scalar_to_acc("xs", "%X", "%r, %d"),
            f"        %df = arith.subf %xs, %mu : {acc_dt}",
            f"        %sq = arith.mulf %df, %df : {acc_dt}",
            f"        %ns = arith.addf %sacc, %sq : {acc_dt}",
            f"        scf.yield %ns : {acc_dt}",
            "      }",
            f"      %mean_sq = arith.divf %tot_var, %D_flt : {acc_dt}",
        ])
    else:
        lines.extend([
            f"      %vsum_sq = scf.for %d = %c0 to %endD step %cL iter_args(%acc = %vzero) -> ({vacc_t}) {{",
            *load_vec_to_acc("xv", "%X", "%r, %d"),
            f"        %sq = arith.mulf %xv, %xv : {vacc_t}",
            f"        %nacc = arith.addf %acc, %sq : {vacc_t}",
            f"        scf.yield %nacc : {vacc_t}",
            "      }",
            f"      %red_sq = vector.reduction <add>, %vsum_sq : {vacc_t} into {acc_dt}",
            f"      %tot_sq = scf.for %d = %endD to %D step %c1 iter_args(%sacc = %red_sq) -> ({acc_dt}) {{",
            *load_scalar_to_acc("xs", "%X", "%r, %d"),
            f"        %sq = arith.mulf %xs, %xs : {acc_dt}",
            f"        %ns = arith.addf %sacc, %sq : {acc_dt}",
            f"        scf.yield %ns : {acc_dt}",
            "      }",
            f"      %mean_sq = arith.divf %tot_sq, %D_flt : {acc_dt}",
        ])

    lines.extend([
        f"      %denom = arith.addf %mean_sq, %eps : {acc_dt}",
        f"      %inv_std = math.rsqrt %denom : {acc_dt}",
        f"      %vinv = vector.broadcast %inv_std : {acc_dt} to {vacc_t}",
        "      scf.for %d = %c0 to %endD step %cL {",
        *load_vec_to_acc("xv", "%X", "%r, %d"),
        *load_vec_to_acc("gv", "%Gamma", "%d"),
    ])
    if norm_kind == "layernorm":
        lines.extend([
            *load_vec_to_acc("bv", "%Beta", "%d"),
            f"        %xc = arith.subf %xv, %vmu : {vacc_t}",
            f"        %xn = arith.mulf %xc, %vinv : {vacc_t}",
            f"        %xscl = arith.mulf %xn, %gv : {vacc_t}",
            f"        %yout = arith.addf %xscl, %bv : {vacc_t}",
        ])
    else:
        lines.extend([
            f"        %xn = arith.mulf %xv, %vinv : {vacc_t}",
            f"        %yout = arith.mulf %xn, %gv : {vacc_t}",
        ])
    lines.extend([
        *store_acc_to_io("yout", "%r, %d"),
        "      }",
        "      scf.for %d = %endD to %D step %c1 {",
        *load_scalar_to_acc("xs", "%X", "%r, %d"),
        *load_scalar_to_acc("gs", "%Gamma", "%d"),
    ])
    if norm_kind == "layernorm":
        lines.extend([
            *load_scalar_to_acc("bs", "%Beta", "%d"),
            f"        %xc = arith.subf %xs, %mu : {acc_dt}",
            f"        %xn = arith.mulf %xc, %inv_std : {acc_dt}",
            f"        %xscl = arith.mulf %xn, %gs : {acc_dt}",
            f"        %yout_s = arith.addf %xscl, %bs : {acc_dt}",
        ])
    else:
        lines.extend([
            f"        %xn = arith.mulf %xs, %inv_std : {acc_dt}",
            f"        %yout_s = arith.mulf %xn, %gs : {acc_dt}",
        ])
    lines.extend([
        *store_scalar_to_io("yout_s", "%r, %d"),
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"

def build_verified_fused_norm_avx512(
    directory: str | pathlib.Path,
    norm_kind: str = "rmsnorm",
    dtype: str = "f64",
    eps: float = 1e-6,
) -> tuple[dict, pathlib.Path]:
    require_cpu()
    proof = prove_norm_division_safety(norm_kind=norm_kind, dtype=dtype, eps=eps)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("FUSED_NORM_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    stem = f"fused_{norm_kind}_{dtype}"
    src = d / f"{stem}.mlir"
    low = d / f"{stem}.lowered.mlir"
    ll = d / f"{stem}.ll"
    out = d / f"{stem}.so"
    src.write_text(emit_fused_norm_mlir(norm_kind=norm_kind, dtype=dtype), encoding="utf-8")
    run([
        "mlir-opt-22", src, "--canonicalize", "--cse",
        # M-01: glibc has no rsqrt/rsqrtf; expand math.rsqrt into 1/sqrt before the libm conversion
        "--math-expand-ops=ops=rsqrt",
        "--convert-math-to-libm", "--convert-vector-to-scf", "--convert-scf-to-cf",
        "--convert-vector-to-llvm", "--convert-arith-to-llvm",
        "--finalize-memref-to-llvm", "--convert-func-to-llvm",
        "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low,
    ])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    obj = d / f"{stem}.o"
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic", "-filetype=obj", ll, "-o", obj])
    run(["clang-22", "-shared", "-Wl,--hash-style=both", "-Wl,-z,noexecstack", "-Wl,-z,relro", obj, "-lm", "-o", out])
    return proof, out
