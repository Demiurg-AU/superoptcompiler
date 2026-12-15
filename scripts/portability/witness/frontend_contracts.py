"""C-07 F16: generator contracts for frontend/*_avx512, derived mechanically from the emitted MLIR
(default parameters) BEFORE any execution, and frozen in frontend_contracts.json with the IR sha256.

Axes recorded per generator:
  element_types, vector_shapes, vector_bytes  - from memref / vector types in the IR
  isa                                         - target flags of the builder pipeline (from its source)
  vector_condition                            - [{memref, arg, axis, min}] from `%r = arith.remui %D, %cW` where
                                                `%D = memref.dim %ARG, %cA` (main vector loop runs iff D >= W)
  condition_status                            - RESOLVED | UNRESOLVED (a remui operand is not a memref.dim)
  guarded                                     - scf.if present: the vector path may be data dependent
  scalar_loop_bounds                          - index arguments used as loop bounds (not visible in descriptors)
  tail                                        - SCALAR_REMAINDER | TRANSFER_BOUNDS | NONE
  degenerate                                  - zero-size axes: zero-trip loops, nothing required
  alignment                                   - vector.load/store without alignment attribute -> element alignment
  numeric_mode                                - fastmath flags, explicit fma, math ops
  vector_path                                 - MANDATORY (vector ops, resolved, unguarded) | OPTIONAL_GUARDED |
                                                COMPILER_DEPENDENT (no vector ops in the IR)

Usage:  python3 frontend_contracts.py write    # (re)derive and freeze
        python3 frontend_contracts.py check    # exit 1 if a frozen contract is stale
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "frontend_contracts.json"

# (module, builder, emitter, emitter kwargs, library file name). Every build_verified_* in frontend/*_avx512.py must
# appear here (coverage test). Names are taken from the builders' source.
TABLE = [
    ("bf16_avx512", "build_verified_bf16_gemm_f32_avx512", "emit_bf16_gemm_f32_mlir", {}, "bf16_gemm.so"),
    ("fp8_avx512", "build_verified_fp8_gemm_f32_avx512", "emit_fp8_gemm_f32_mlir", {"fmt": "e4m3"}, "fp8_e4m3_gemm.so"),
    ("fp8_avx512", "build_verified_fp8_gemm_f32_avx512", "emit_fp8_gemm_f32_mlir", {"fmt": "e5m2"}, "fp8_e5m2_gemm.so"),
    ("fused_attention_avx512", "build_verified_batched_mha_attention_avx512", "emit_batched_mha_fused_attention_f64_mlir", {}, "batched_mha.so"),
    ("fused_attention_avx512", "build_verified_batched_mha_attention_bf16_avx512", "emit_batched_mha_fused_attention_bf16_mlir", {}, "batched_mha_bf16.so"),
    ("fused_attention_avx512", "build_verified_fused_attention_avx512", "emit_fused_self_attention_f64_mlir", {}, "fused_attn.so"),
    ("fused_mlp_avx512", "build_verified_fused_gated_mlp_avx512", "emit_fused_gated_mlp_mlir", {"act_kind": "swiglu", "dtype": "f64"}, "fused_swiglu_f64.so"),
    ("fused_mlp_avx512", "build_verified_fused_gated_mlp_avx512", "emit_fused_gated_mlp_mlir", {"act_kind": "geglu", "dtype": "f64"}, "fused_geglu_f64.so"),
    ("fused_norm_avx512", "build_verified_fused_norm_avx512", "emit_fused_norm_mlir", {"norm_kind": "rmsnorm", "dtype": "f64"}, "fused_rmsnorm_f64.so"),
    ("fused_norm_avx512", "build_verified_fused_norm_avx512", "emit_fused_norm_mlir", {"norm_kind": "layernorm", "dtype": "f64"}, "fused_layernorm_f64.so"),
    ("gemm_avx512", "build_verified_cache_blocked_gemm_avx512", "emit_cache_blocked_gemm_avx512", {}, "gemm_cb.so"),
    ("gemm_avx512", "build_verified_float_generalized_gemm_avx512", "emit_float_generalized_gemm_avx512", {"dtype": "f64"}, "gemm_f64.so"),
    ("gemm_avx512", "build_verified_float_generalized_gemm_avx512", "emit_float_generalized_gemm_avx512", {"dtype": "f32"}, "gemm_f32.so"),
    ("gemm_avx512", "build_verified_gemm_avx512", "emit_gemm_avx512", {}, "gemm.so"),
    ("gemm_avx512", "build_verified_generalized_gemm_avx512", "emit_generalized_gemm_avx512", {}, "gemm_gen.so"),
    ("gemm_avx512", "build_verified_packed_ab_8x16_gemm_f64_avx512", "emit_packed_ab_8x16_gemm_f64_avx512", {}, "gemm_packed8x16.so"),
    ("gemm_avx512", "build_verified_packed_b_gemm_f64_avx512", "emit_packed_b_gemm_f64_avx512", {}, "gemm_packed.so"),
    ("hadamard_mxfp4_avx512", "build_verified_hadamard_mxfp4_avx512", "emit_hadamard_fwht_f64_mlir", {}, "hadamard_fwht_f64.so"),
    ("hadamard_mxfp4_avx512", "build_verified_hadamard_mxfp4_avx512", "emit_mxfp4_gemm_f32_mlir", {}, "mxfp4_gemm_f32.so"),
    ("mla_absorption_avx512", "build_verified_mla_absorbed_attention_avx512", "emit_mla_absorbed_attention_mlir", {}, "mla_attn.so"),
    ("online_flash_gqa_avx512", "build_verified_online_flash_gqa_avx512", "emit_online_flash_gqa_mlir", {"dtype": "f64"}, "online_flash_gqa_f64.so"),
    ("paged_kv_attention_avx512", "build_verified_paged_kv_attention_avx512", "emit_paged_kv_gqa_attention_mlir", {}, "paged_kv.so"),
    ("rope_avx512", "build_verified_rope_4d_avx512", "emit_rope_4d_mlir", {"dtype": "f64"}, "rope_4d_f64.so"),
    ("speculative_tree_attention_avx512", "build_verified_speculative_tree_attention_avx512", "emit_speculative_tree_attention_mlir", {}, "tree_attn.so"),
    ("tensor_kernels_avx512", "build_verified_conv2d_avx512", "emit_conv2d_f64_avx512", {}, "conv2d.so"),
    ("tensor_kernels_avx512", "build_verified_conv2d_bias_relu_avx512", "emit_conv2d_bias_relu_f64_avx512", {}, "fused_conv.so"),
    ("tensor_kernels_avx512", "build_verified_pool2d_avx512", "emit_pool2d_f64_avx512", {"mode": "max"}, "pool2d_max.so"),
    ("tensor_kernels_avx512", "build_verified_pool2d_avx512", "emit_pool2d_f64_avx512", {"mode": "avg"}, "pool2d_avg.so"),
    ("tensor_kernels_avx512", "build_verified_transpose_2d_avx512", "emit_transpose_2d_f64_avx512", {}, "transpose.so"),
    ("vnni_int8_avx512", "build_verified_int8_vnni_gemm_avx512", "emit_int8_vnni_gemm_mlir", {}, "vnni_int8.so"),
]

_BITS = {"f64": 64, "f32": 32, "f16": 16, "bf16": 16, "i64": 64, "i32": 32, "i16": 16, "i8": 8, "i4": 4}


def _func_signature(ir: str):
    m = re.search(r"func\.func @([A-Za-z0-9_]+)\(([^)]*)\)", ir)
    if not m:
        return None, []
    args = [a.strip() for a in m.group(2).split(",") if a.strip()]
    memrefs = []
    for a in args:
        nm, _, ty = a.partition(":")
        if "memref<" in ty:
            memrefs.append({"arg": nm.strip(), "type": ty.strip()})
    return m.group(1), memrefs


def _pipeline(module: str, builder: str) -> dict:
    src = inspect.getsource(getattr(importlib.import_module(f"frontend.{module}"), builder))
    if "compile_optimized_kernel" in src:
        flags = re.findall(r'"(-march=[a-z0-9-]+|-mcpu=[a-z0-9-]+)"', src)
        return {"pipeline": "clang-22 -O3 on lowered LLVM IR (loop/SLP vectorizers enabled)", "target": flags or ["UNSPECIFIED"]}
    flags = re.findall(r'"(-mcpu=[a-z0-9-]+|-march=[a-z0-9-]+|-mattr=[^"]+)"', src)
    return {"pipeline": "llc-22 -O3 (no IR loop vectorizer)", "target": flags or ["UNSPECIFIED"]}


def derive(ir: str) -> dict:
    """Pure function of the IR text."""
    fname, memrefs = _func_signature(ir)
    ordinal = {m["arg"]: i for i, m in enumerate(memrefs)}
    consts = dict(re.findall(r"(%[A-Za-z0-9_]+) = arith\.constant (\d+) : index", ir))
    dims = {d: (a, consts.get(c)) for d, a, c in re.findall(r"(%[A-Za-z0-9_]+) = memref\.dim (%[A-Za-z0-9_]+), (%[A-Za-z0-9_]+)", ir)}
    conds, unresolved = [], []
    for _, val, div in re.findall(r"(%[A-Za-z0-9_]+) = arith\.remui (%[A-Za-z0-9_]+), (%[A-Za-z0-9_]+)", ir):
        w = consts.get(div)
        if val in dims and dims[val][0] in ordinal and dims[val][1] is not None and w is not None:
            arg, axis = dims[val]
            conds.append({"memref": ordinal[arg], "arg": arg, "axis": int(axis), "min": int(w)})
        else:
            unresolved.append({"value": val, "divisor": div})
    vtypes = sorted(set(re.findall(r"vector<((?:\d+x)+)([a-z0-9]+)>", ir)))
    shapes = sorted({f"{s}{t}" for s, t in vtypes})
    vbytes = sorted({_BITS.get(t, 0) * eval("*".join(s.rstrip("x").split("x"))) // 8 for s, t in vtypes})
    has_vec = bool(re.search(r"\bvector\.(load|store|transfer_read|transfer_write|fma|reduction|contract)\b", ir)) or \
        bool(re.search(r"arith\.[a-z]+ [^\n]*: vector<", ir))
    guarded = "scf.if" in ir
    m = re.search(r"func\.func @[A-Za-z0-9_]+\(([^)]*)\)", ir)
    idx_args = [a.split(":")[0].strip() for a in (m.group(1).split(",") if m else []) if a.strip().endswith(": index")]
    bounds = re.findall(r"scf\.for %[A-Za-z0-9_]+ = (%[A-Za-z0-9_]+) to (%[A-Za-z0-9_]+)", ir)
    scalar_bounds = sorted({a for a in idx_args for lo, hi in bounds if a in (lo, hi)})
    if not has_vec:
        path = "COMPILER_DEPENDENT"
    elif guarded or unresolved or scalar_bounds or not conds:
        path = "OPTIONAL_GUARDED"
    else:
        path = "MANDATORY"
    tail = ("TRANSFER_BOUNDS" if "vector.transfer_read" in ir else
            "SCALAR_REMAINDER" if conds and "memref.load" in ir else "NONE")
    aligns = sorted(set(int(x) for x in re.findall(r"alignment\s*=\s*(\d+)", ir)))
    return {
        "symbol": f"_mlir_ciface_{fname}" if fname else None,
        "element_types": sorted({re.search(r"x([a-z0-9]+)>$", m["type"]).group(1) for m in memrefs
                                 if re.search(r"x([a-z0-9]+)>$", m["type"])}),
        "memrefs": memrefs,
        "vector_shapes": shapes, "vector_bytes": vbytes,
        "vector_condition": conds, "condition_status": "UNRESOLVED" if unresolved else ("RESOLVED" if conds else "NONE"),
        "guarded": guarded, "scalar_loop_bounds": scalar_bounds, "tail": tail,
        "degenerate": "an axis of size 0 gives zero-trip loops: no computation, vector ISA not required",
        "alignment": {"explicit": aligns, "vector_access": "element alignment (no alignment attribute on vector.load/store)"},
        "numeric_mode": {"fastmath": sorted(set(re.findall(r"fastmath<([a-z,]+)>", ir))) or ["none"],
                         "explicit_fma": bool(re.search(r"\b(vector\.fma|math\.fma)\b", ir)),
                         "math_ops": sorted(set(re.findall(r"\bmath\.([a-z_]+)\b", ir)))},
        "vector_path": path,
        "ir_sha256": hashlib.sha256(ir.encode()).hexdigest(),
    }


def build_contracts() -> list[dict]:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    out = []
    for mod, builder, emitter, kw, so in TABLE:
        ir = getattr(importlib.import_module(f"frontend.{mod}"), emitter)(**kw)
        c = {"match": so, "generator": f"frontend/{mod}.py:{emitter}", "params": kw, "builder": builder,
             "isa": _pipeline(mod, builder), **derive(ir)}
        c["basis"] = f"C-07 extractor: derived from emitted MLIR (sha256 {c['ir_sha256'][:12]}) before execution"
        out.append(c)
    return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "check"
    fresh = build_contracts()
    if cmd == "write":
        OUT.write_text(json.dumps({"description": __doc__.splitlines()[0], "contracts": fresh}, indent=1) + "\n")
        print(f"wrote {len(fresh)} contracts")
        return 0
    frozen = json.loads(OUT.read_text())["contracts"]
    stale = [f["match"] for f, g in zip(frozen, fresh) if f != g] + (["COUNT"] if len(frozen) != len(fresh) else [])
    print(json.dumps({"stale": stale, "n": len(fresh)}))
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
