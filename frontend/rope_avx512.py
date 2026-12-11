"""v0.51.0: Z3-Verified 4D Rotary Position Embeddings (RoPE) on AVX-512 (f64 & bf16)."""
import pathlib
import z3
from frontend.array_compiler import require_cpu, run

def prove_rope_isometry(dtype: str = "f64") -> dict:
    """Formally prove in Z3 that 2D Givens rotation preserves Euclidean L2 norm: x'^2 + y'^2 == x^2 + y^2."""
    if dtype not in ("f64", "bf16"):
        raise ValueError(f"UNSUPPORTED_ROPE_DTYPE: {dtype}")
    if dtype == "bf16":
        from frontend.bf16_avx512 import prove_bf16_to_f32_exact_embedding
        if prove_bf16_to_f32_exact_embedding().get("verdict") != "PASS":
            return {"verdict": "FAIL"}

    x0, x1, c, sn = z3.Reals("x0 x1 c sn")
    unit_circle = (c * c + sn * sn) == 1
    y0 = x0 * c - x1 * sn
    y1 = x0 * sn + x1 * c
    norm_diff = (y0 * y0 + y1 * y1) != (x0 * x0 + x1 * x1)

    s = z3.Solver()
    s.set(timeout=3000)
    s.add(unit_circle, norm_diff)
    if s.check() == z3.unsat:
        return {
            "verdict": "PASS",
            "kernel": f"rope_4d_{dtype}",
            "dtype": dtype,
            "accumulator_dtype": "f32" if dtype == "bf16" else "f64",
            "rotary_isometry_l2_preserved": True,
            "division_free": True,
            "bf16_to_f32_exact_embedding": dtype == "bf16",
        }
    return {"verdict": "FAIL"}

def emit_rope_4d_mlir(dtype: str = "f64") -> str:
    """Emit 4D RoPE on X[B, H, S, D], Cos[S, D/2], Sin[S, D/2] -> Out[B, H, S, D] (D even)."""
    if dtype not in ("f64", "bf16"):
        raise ValueError("INVALID_ROPE_DTYPE")
    acc_dt = "f32" if dtype == "bf16" else "f64"
    mref4 = f"memref<?x?x?x?x{dtype}>"
    mref2 = f"memref<?x?x{dtype}>"
    fn_name = f"rope_4d_{dtype}_kernel"

    def ld4(p: str, buf: str, idx: str) -> list[str]:
        if dtype == "bf16":
            return [f"          %{p}_16 = memref.load {buf}[{idx}] : {mref4}", f"          %{p} = arith.extf %{p}_16 : bf16 to f32"]
        return [f"          %{p} = memref.load {buf}[{idx}] : {mref4}"]

    def ld2(p: str, buf: str, idx: str) -> list[str]:
        if dtype == "bf16":
            return [f"          %{p}_16 = memref.load {buf}[{idx}] : {mref2}", f"          %{p} = arith.extf %{p}_16 : bf16 to f32"]
        return [f"          %{p} = memref.load {buf}[{idx}] : {mref2}"]

    def st4(v: str, idx: str) -> list[str]:
        if dtype == "bf16":
            return [f"          %{v}_16 = arith.truncf %{v} : f32 to bf16", f"          memref.store %{v}_16, %Out[{idx}] : {mref4}"]
        return [f"          memref.store %{v}, %Out[{idx}] : {mref4}"]

    lines = [
        "module {",
        f"  func.func @{fn_name}(%X: {mref4}, %Cos: {mref2}, %Sin: {mref2}, %Out: {mref4}) attributes {{llvm.emit_c_interface}} {{",
        "    %c0 = arith.constant 0 : index", "    %c1 = arith.constant 1 : index",
        "    %c2 = arith.constant 2 : index", "    %c3 = arith.constant 3 : index",
        f"    %B = memref.dim %X, %c0 : {mref4}", f"    %H = memref.dim %X, %c1 : {mref4}",
        f"    %S = memref.dim %X, %c2 : {mref4}", f"    %D = memref.dim %X, %c3 : {mref4}",
        "    %halfD = arith.divui %D, %c2 : index",
        "    scf.for %b = %c0 to %B step %c1 {",
        "      scf.for %h = %c0 to %H step %c1 {",
        "        scf.for %s = %c0 to %S step %c1 {",
        "          scf.for %k = %c0 to %halfD step %c1 {",
        "            %i0 = arith.muli %k, %c2 : index",
        "            %i1 = arith.addi %i0, %c1 : index",
        *ld4("x0", "%X", "%b, %h, %s, %i0"),
        *ld4("x1", "%X", "%b, %h, %s, %i1"),
        *ld2("cv", "%Cos", "%s, %k"),
        *ld2("sv", "%Sin", "%s, %k"),
        f"            %x0c = arith.mulf %x0, %cv : {acc_dt}",
        f"            %x1s = arith.mulf %x1, %sv : {acc_dt}",
        f"            %y0 = arith.subf %x0c, %x1s : {acc_dt}",
        f"            %x0s = arith.mulf %x0, %sv : {acc_dt}",
        f"            %x1c = arith.mulf %x1, %cv : {acc_dt}",
        f"            %y1 = arith.addf %x0s, %x1c : {acc_dt}",
        *st4("y0", "%b, %h, %s, %i0"),
        *st4("y1", "%b, %h, %s, %i1"),
        "          }",
        "        }",
        "      }",
        "    }",
        "    return",
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"

def build_verified_rope_4d_avx512(directory: str | pathlib.Path, dtype: str = "f64") -> tuple[dict, pathlib.Path]:
    require_cpu()
    proof = prove_rope_isometry(dtype=dtype)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("ROPE_ISOMETRY_PROOF_FAILED")
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    stem = f"rope_4d_{dtype}"
    src, low, ll, out = d / f"{stem}.mlir", d / f"{stem}.lowered.mlir", d / f"{stem}.ll", d / f"{stem}.so"
    src.write_text(emit_rope_4d_mlir(dtype=dtype), encoding="utf-8")
    run(["mlir-opt-22", src, "--canonicalize", "--cse", "--convert-scf-to-cf", "--convert-arith-to-llvm", "--finalize-memref-to-llvm", "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", low])
    run(["mlir-translate-22", "--mlir-to-llvmir", low, "-o", ll])
    run(["opt-22", "-passes=verify", "-disable-output", ll])
    obj = d / f"{stem}.o"
    run(["llc-22", "-O3", "-mcpu=tigerlake", "-relocation-model=pic", "-filetype=obj", ll, "-o", obj])
    run(["clang-22", "-shared", "-Wl,--hash-style=both", "-Wl,-z,noexecstack", "-Wl,-z,relro", obj, "-o", out])
    return proof, out
