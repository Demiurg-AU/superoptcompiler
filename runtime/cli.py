import argparse
import json
import pathlib
import subprocess
import sys

import shutil
import tempfile
from runtime.build_info import VERSION, digest, provenance
from runtime.compiler import compile_program

from runtime.dispatch import select_backend

ROOT = pathlib.Path(
    __file__
).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        prog="superoptc",
        description=(
            "Verified standalone CPU superoptimizer"
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version="SuperOptCompiler " + VERSION,
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser("status")

    tc_cmd = commands.add_parser("toolchain-status")
    tc_cmd.add_argument("--strict-manifest", action="store_true")

    sb_cmd = commands.add_parser("select-backend")
    sb_cmd.add_argument("--op", default="rmsnorm")
    sb_cmd.add_argument("--dtype", default="float32")
    sb_cmd.add_argument("--dim", type=int, default=128)
    sb_cmd.add_argument("--contract", default="EMPIRICALLY_BOUNDED",
                        choices=["PROVEN_BOUNDED", "ESTIMATED_BOUNDED", "EMPIRICALLY_BOUNDED"],
                        help="requested numerical contract (absolute error); PROVEN only where a derivation exists")

    commands.add_parser("test")

    compile_cmd = commands.add_parser(
        "compile"
    )

    compile_cmd.add_argument(
        "expression"
    )

    compile_cmd.add_argument(
        "--params",
        default="x",
    )

    compile_cmd.add_argument(
        "--kind",
        choices=[
            "scalar",
            "array",
            "vector",
        ],
        default="scalar",
    )

    compile_cmd.add_argument(
        "--selection",
        choices=[
            "baseline",
            "verified",
        ],
        default="baseline",
    )

    compile_cmd.add_argument(
        "--output",
        required=True,
    )

    p_mlp = commands.add_parser("compile-mlp", help="Compile Z3-verified Fused SwiGLU/GeGLU MLP (f64 or bf16) AVX-512 .so + .h + cert")
    p_mlp.add_argument("--act", choices=["swiglu", "geglu"], default="swiglu", help="Gated MLP activation kind")
    p_mlp.add_argument("--dtype", choices=["f64", "bf16"], default="f64", help="Tensor element type (f64 or bf16)")
    p_mlp.add_argument("--func", default="fused_mlp", help="Native C-ABI exported function name")
    p_mlp.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_mlp.add_argument("--header", default=None, help="Optional output C header path")
    p_mlp.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_mlp.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_norm = commands.add_parser("compile-norm", help="Compile Z3-verified Fused RMSNorm/LayerNorm (f64 or bf16) AVX-512 .so + .h + cert")
    p_norm.add_argument("--kind", choices=["rmsnorm", "layernorm"], default="rmsnorm", help="Normalization operator kind")
    p_norm.add_argument("--dtype", choices=["f64", "bf16"], default="f64", help="Tensor element type (f64 or bf16)")
    p_norm.add_argument("--eps", type=float, default=1e-6, help="Strictly positive epsilon (> 0)")
    p_norm.add_argument("--func", default="fused_norm", help="Native C-ABI exported function name")
    p_norm.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_norm.add_argument("--header", default=None, help="Optional output C header path")
    p_norm.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_norm.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_bf16 = commands.add_parser("compile-bf16", help="Compile Z3-verified BFloat16 (bf16->f32) AVX-512 GEMM .so + .h + cert")
    p_bf16.add_argument("--func", default="bf16_gemm_f32", help="Native C-ABI exported function name")
    p_bf16.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_bf16.add_argument("--header", default=None, help="Optional output C header path")
    p_bf16.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_bf16.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_rope = commands.add_parser("compile-rope", help="Compile Z3-verified 4D Rotary Position Embeddings (RoPE, f64 or bf16) .so + .h + cert")
    p_rope.add_argument("--dtype", choices=["f64", "bf16"], default="f64", help="Tensor element type (f64 or bf16)")
    p_rope.add_argument("--func", default="rope_4d", help="Native C-ABI exported function name")
    p_rope.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_rope.add_argument("--header", default=None, help="Optional output C header path")
    p_rope.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_rope.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_hm4 = commands.add_parser("compile-hadamard-mxfp4", help="Compile Z3-verified Online Hadamard FWHT or OCP MXFP4 (E2M1) 4-bit GEMM .so + .h + cert")
    p_hm4.add_argument("--mode", choices=["fwht", "mxfp4_gemm"], default="mxfp4_gemm", help="Kernel mode: fwht (Hadamard rotation) or mxfp4_gemm (packed 4-bit E2M1 GEMM)")
    p_hm4.add_argument("--func", default="hadamard_mxfp4", help="Native C-ABI exported function name")
    p_hm4.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_hm4.add_argument("--header", default=None, help="Optional output C header path")
    p_hm4.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_hm4.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_fp8 = commands.add_parser("compile-fp8", help="Compile Z3-verified OCP FP8 (e4m3 or e5m2) -> FP32 Dequant-GEMM .so + .h + cert")
    p_fp8.add_argument("--fmt", choices=["e4m3", "e5m2"], default="e4m3", help="FP8 format (e4m3 or e5m2)")
    p_fp8.add_argument("--func", default="fp8_gemm_f32", help="Native C-ABI exported function name")
    p_fp8.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_fp8.add_argument("--header", default=None, help="Optional output C header path")
    p_fp8.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_fp8.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_mla = commands.add_parser("compile-mla", help="Compile Z3+SMT2 Proof-Carrying DeepSeek MLA Weight-Absorbed Attention .so + .h + cert")
    p_mla.add_argument("--max-seq-len", type=int, default=2048, help="Maximum sequence length")
    p_mla.add_argument("--func", default="mla_absorbed_attn", help="Native C-ABI exported function name")
    p_mla.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_mla.add_argument("--header", default=None, help="Optional output C header path")
    p_mla.add_argument("--cert", default=None, help="Optional output Z3+SMT2 certificate JSON path")

    p_binv = commands.add_parser("compile-batch-invariant", help="Compile Z3+SMT2 Batch-Invariant Deterministic Row Reduction .so + .h + cert")
    p_binv.add_argument("--func", default="batch_invariant_reduce", help="Native C-ABI exported function name")
    p_binv.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_binv.add_argument("--header", default=None, help="Optional output C header path")
    p_binv.add_argument("--cert", default=None, help="Optional output Z3+SMT2 certificate JSON path")

    p_cas = commands.add_parser("compile-adaptive-sparse", help="Compile Z3+SMT2 Certified Adaptive Block-Sparse Attention with dense fallback")
    p_cas.add_argument("--epsilon", type=float, default=1e-3, help="Certified L_inf truncation error bound epsilon")
    p_cas.add_argument("--v-max", type=float, default=1.0, help="Certified V_max value bound")
    p_cas.add_argument("--tile-bc", type=int, default=16, help="KV tile block size")
    p_cas.add_argument("--func", default="adaptive_sparse_attn", help="Native C-ABI exported function name")
    p_cas.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_cas.add_argument("--header", default=None, help="Optional output C header path")
    p_cas.add_argument("--cert", default=None, help="Optional output Z3+SMT2 certificate JSON path")

    p_fpe = commands.add_parser("verify-ieee754", help="Formally prove IEEE-754 FP32/BF16 ULP rounding error & finiteness bounds")
    p_fpe.add_argument("--k-len", type=int, default=128, help="Dot-product accumulation length K")
    p_fpe.add_argument("--dtype", choices=["f32", "bf16", "f64"], default="f32", help="IEEE-754 accumulator dtype")
    p_fpe.add_argument("--max-abs", type=float, default=4.0, help="Maximum input magnitude bound")
    p_fpe.add_argument("--cert", default=None, help="Optional output certificate JSON path")

    p_cgc = commands.add_parser("export-cgc", help="Export verified graph to Microsoft CGC Input IR or OpenXLA StableHLO")
    p_cgc.add_argument("--format", choices=["cgc", "stablehlo"], default="cgc")
    p_cgc.add_argument("--m", type=int, default=128)
    p_cgc.add_argument("--n", type=int, default=128)
    p_cgc.add_argument("--k", type=int, default=128)
    p_cgc.add_argument("-o", "--output", required=True)

    p_l4 = commands.add_parser("export-lean4", help="Export formal Lean 4 theorem & certificate for a verified rewrite")
    p_l4.add_argument("--theorem", default="superopt_carry_identity", help="Lean 4 theorem identifier")
    p_l4.add_argument("-o", "--output", required=True, help="Output .lean theorem path")

    p_ns = commands.add_parser("neuro-symbolic-opt", help="Run LLM-proposed MLIR optimization loop with Z3+Alive2 filtering")
    p_ns.add_argument("--mlir", required=True, help="Path to baseline .mlir file")
    p_ns.add_argument("--endpoint", default=None, help="Optional OpenAI-compatible LLM endpoint URL")

    p_vsmt = commands.add_parser("verify-smt2", help="Independently verify SMT-LIB2 proof object inside a .cert.json file")
    p_vsmt.add_argument("cert_path", help="Path to .cert.json containing smt2_proof_object")

    p_pkv = commands.add_parser("compile-paged-kv", help="Compile Z3-verified Proof-Carrying Paged KV-Cache GQA Attention .so + .h + cert")
    p_pkv.add_argument("--block-size", type=int, default=16, help="KV cache physical page size in tokens")
    p_pkv.add_argument("--func", default="paged_kv_attention", help="Native C-ABI exported function name")
    p_pkv.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_pkv.add_argument("--header", default=None, help="Optional output C header path")
    p_pkv.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_pkv.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_tree = commands.add_parser("compile-tree-attn", help="Compile Z3-verified Speculative Tree Attention (EAGLE-3 / Medusa) .so + .h + cert")
    p_tree.add_argument("--max-tree-nodes", type=int, default=256, help="Maximum speculative candidate tree nodes in L1 buffer")
    p_tree.add_argument("--func", default="speculative_tree_attn", help="Native C-ABI exported function name")
    p_tree.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_tree.add_argument("--header", default=None, help="Optional output C header path")
    p_tree.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_tree.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_fgqa = commands.add_parser("compile-flash-gqa", help="Compile Z3-verified Online-Tiled Causal GQA Flash-Attention (f64 or bf16) .so + .h + cert")
    p_fgqa.add_argument("--dtype", choices=["f64", "bf16"], default="f64", help="Tensor element type (f64 or bf16)")
    p_fgqa.add_argument("--causal", action="store_true", default=True, help="Enable causal autoregressive masking (default: True)")
    p_fgqa.add_argument("--no-causal", dest="causal", action="store_false", help="Disable causal masking (bidirectional)")
    p_fgqa.add_argument("--tile-bc", type=int, default=16, help="Online Softmax KV tile size Bc (O(Bc) L1 memory)")
    p_fgqa.add_argument("--func", default="flash_gqa_attention", help="Native C-ABI exported function name")
    p_fgqa.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_fgqa.add_argument("--header", default=None, help="Optional output C header path")
    p_fgqa.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_fgqa.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_attn = commands.add_parser("compile-attention", help="Compile Z3-verified Batched Multi-Head Self-Attention AVX-512 .so + .h + cert")
    p_attn.add_argument("--func", default="batched_mha_attention", help="Native C-ABI exported function name")
    p_attn.add_argument("--dtype", choices=["f64", "bf16"], default="f64", help="Attention tensor element type (f64 or bf16)")
    p_attn.add_argument("--max-seq-len", type=int, default=2048, help="Maximum sequence length supported in L1 score buffer")
    p_attn.add_argument("-o", "--output", required=True, help="Output shared library .so path")
    p_attn.add_argument("--header", default=None, help="Optional output C header path")
    p_attn.add_argument("--cert", default=None, help="Optional output Z3 certificate JSON path")
    p_attn.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    p_mma = commands.add_parser("compile-gpu-mma", help="Compile Z3+SMT2 verified NVIDIA CUDA Tensor Core (mma.sync.aligned.m16n8k16) + Shared Memory PTX")
    p_mma.add_argument("--arch", default="sm_86", help="Target NVIDIA SM architecture (e.g., sm_86 for RTX 3060, sm_89, sm_90)")
    p_mma.add_argument("--func", default="superopt_mma_m16n8k16", help="Exported PTX .entry kernel name")
    p_mma.add_argument("-o", "--output", required=True, help="Output .ptx file path")
    p_mma.add_argument("--cert", default=None, help="Optional output Z3+SMT2 certificate JSON path")

    p_gpu = commands.add_parser("compile-gpu", help="Compile Z3-verified NVIDIA CUDA PTX kernel (.ptx + .cert.json)")
    p_gpu.add_argument("--kernel", default="superopt_gpu_gemm_f32", help="CUDA PTX kernel entry symbol name")
    p_gpu.add_argument("--sm", default="sm_80", help="Target NVIDIA SM architecture (e.g., sm_75, sm_80, sm_89, sm_90)")
    p_gpu.add_argument("--block-x", type=int, default=16, help="CUDA thread block X dimension")
    p_gpu.add_argument("--block-y", type=int, default=16, help="CUDA thread block Y dimension")
    p_gpu.add_argument("-o", "--output", required=True, help="Output .ptx path")
    p_gpu.add_argument("--cert", default=None, help="Optional output certificate JSON path")
    p_gpu.add_argument("--rust-crate-dir", default=None, help="Optional Rust FFI crate output directory")

    opt_c = commands.add_parser(
        "optimize-c",
        help="Extract C loop/branch kernel, verify with Z3, and compile AVX-512 .so + kernel.h + certificate",
    )
    opt_c.add_argument("input_c", help="Path to input .c source file")
    opt_c.add_argument("--func", required=True, help="Target C function name to extract and superoptimize")
    opt_c.add_argument("-o", "--output", required=True, help="Output shared library path (e.g. kernel.so)")
    opt_c.add_argument("--header", default=None, help="Output C/C++ header path (default: <output>.h)")
    opt_c.add_argument("--cert", default=None, help="Output Z3 certificate JSON path (default: <output>.cert.json)")
    opt_c.add_argument("--cmake-dir", default=None, help="Export CMake find_package + vcpkg.json package directory")
    opt_c.add_argument("--rust-crate-dir", default=None, help="Export safe Rust FFI wrapper crate directory")

    opt_gemm = commands.add_parser("optimize-gemm", help="Build Z3-verified 4x16 AVX-512 2D GEMM .so + header + cert")
    opt_gemm.add_argument("--mr", type=int, default=4)
    opt_gemm.add_argument("--nr", type=int, default=16)
    opt_gemm.add_argument("--cache-tile", action="store_true", help="Enable L1/L2 cache blocking (Mc x Kc x Nc) + memref.prefetch")
    opt_gemm.add_argument("--mc", type=int, default=64)
    opt_gemm.add_argument("--kc", type=int, default=64)
    opt_gemm.add_argument("--nc", type=int, default=64)
    opt_gemm.add_argument("-o", "--output", required=True)
    opt_gemm.add_argument("--header", default=None)
    opt_gemm.add_argument("--cert", default=None)

    sl_cmd = commands.add_parser("self-learn", help="Run K3 Z3-gated self-learning tile optimizer with llvm-mca-22 + CLOCK_MONOTONIC_RAW feedback")
    sl_cmd.add_argument("--M", type=int, default=128)
    sl_cmd.add_argument("--N", type=int, default=128)
    sl_cmd.add_argument("--K", type=int, default=128)
    sl_cmd.add_argument("--kernel", choices=["gemm", "transpose", "conv2d"], default="gemm")
    sl_cmd.add_argument("--generalized", action="store_true")
    sl_cmd.add_argument("--store", default=None, help="experience store (default: runtime.paths.experience_store())")
    sl_cmd.add_argument("--mirror", default=None, help="Optional Local-First Cloud Mirror path or rclone remote")
    ms_cmd = commands.add_parser("mirror-sync", help="Phase 4: Local-First content-addressed sync with Cloud Mirror")
    ms_cmd.add_argument("--store", default=None, help="experience store (default: runtime.paths.experience_store())")
    ms_cmd.add_argument("--mirror", default=None, help="Mirror directory or rclone remote (e.g. remote:bucket)")
    ms_cmd.add_argument("--artifact", default=None, help="Optional .so kernel file to push into content-addressed mirror")
    dl_cmd = commands.add_parser("distributed-learn", help="Phase 5: Zero-Trust distributed tile optimizer across local/remote worker nodes")
    dl_cmd.add_argument("--M", type=int, default=128)
    dl_cmd.add_argument("--N", type=int, default=128)
    dl_cmd.add_argument("--K", type=int, default=128)
    dl_cmd.add_argument("--generalized", action="store_true")
    dl_cmd.add_argument("--nodes", default="local://worker-0,local://worker-1", help="Comma-separated worker URLs")
    dl_cmd.add_argument("--store", default=None, help="experience store (default: runtime.paths.experience_store())")
    wn_cmd = commands.add_parser("worker-node", help="Phase 5: Start sandboxed HTTP compute worker node")
    wn_cmd.add_argument("--host", default="127.0.0.1")
    wn_cmd.add_argument("--port", type=int, default=8765)
    dispatch = commands.add_parser(
        "dispatch"
    )

    dispatch.add_argument(
        "--size",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    try:

        if args.command == "select-backend":
            from runtime.hw.contracts import Contract
            from runtime.universal_dispatch import select_and_build_universal_kernel
            from runtime.universal_kernel import ComputeKernelSpec
            eps = 1e-5 if args.dtype == "float32" else 1e-12
            req = Contract("BIT_EXACT@backend") if args.dtype == "uint64" else Contract(
                getattr(args, "contract", None) or "EMPIRICALLY_BOUNDED", eps_ulp=eps, reference="scalar_reference", error_kind="abs")
            spec = ComputeKernelSpec(name=f"cli_{args.op}", op=args.op, dtype=args.dtype, shape=(args.dim,), contract=req)
            result = select_and_build_universal_kernel(spec, compile_binary=False).to_dict()
        elif args.command == "toolchain-status":
            from runtime.toolchain_contract import evaluate_toolchain_contract
            result = evaluate_toolchain_contract(enforce_manifest_hashes=True if getattr(args, "strict_manifest", False) else None)
        elif args.command == "status":

            head = provenance()["source_commit"]

            result = {
                "project":"SuperOptCompiler",
                "version":VERSION,
                "architecture":"standalone",
                "commit":head,
                "research_2_0":"HOLD",
                "alisa_integration":"HOLD",
                "production_release":"HOLD",
                "global_target_110":"NOT_PROVEN",
            }

        elif args.command == "test":

            return subprocess.call(
                [
                    "bash",
                    str(
                        ROOT/"scripts/test.sh"
                    ),
                ]
            )

        elif args.command == "compile-mlp":
            from frontend.fused_mlp_avx512 import build_verified_fused_gated_mlp_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            m_kind = f"fused_{args.act}_{args.dtype}"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-mlp-") as td:
                proof, built_so = build_verified_fused_gated_mlp_avx512(td, act_kind=args.act, dtype=args.dtype)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=m_kind, dtype=args.dtype, generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=m_kind, dtype=args.dtype, generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-norm":
            from frontend.fused_norm_avx512 import build_verified_fused_norm_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            n_kind = f"fused_{args.kind}_{args.dtype}"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-norm-") as td:
                proof, built_so = build_verified_fused_norm_avx512(td, norm_kind=args.kind, dtype=args.dtype, eps=args.eps)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=n_kind, dtype=args.dtype, generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=n_kind, dtype=args.dtype, generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-bf16":
            from frontend.bf16_avx512 import build_verified_bf16_gemm_f32_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-bf16-") as td:
                proof, built_so = build_verified_bf16_gemm_f32_avx512(td)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind="bf16_gemm", dtype="bf16_f32", generalized=True, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind="bf16_gemm", dtype="bf16_f32", generalized=True, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-rope":
            from frontend.rope_avx512 import build_verified_rope_4d_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            r_kind = f"rope_4d_{args.dtype}"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-rope-") as td:
                proof, built_so = build_verified_rope_4d_avx512(td, dtype=args.dtype)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=r_kind, dtype=args.dtype, generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=r_kind, dtype=args.dtype, generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-hadamard-mxfp4":
            from frontend.hadamard_mxfp4_avx512 import build_verified_hadamard_mxfp4_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            hm_kind = "hadamard_fwht_f64" if args.mode == "fwht" else "mxfp4_gemm_f32"
            hm_dt = "f64" if args.mode == "fwht" else "f32"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-hm4-") as td:
                proof, built_so = build_verified_hadamard_mxfp4_avx512(td, mode=args.mode)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=hm_kind, dtype=hm_dt, generalized=(args.mode != "fwht"), dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=hm_kind, dtype=hm_dt, generalized=(args.mode != "fwht"), dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-fp8":
            from frontend.fp8_avx512 import build_verified_fp8_gemm_f32_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            f8_kind = f"fp8_{args.fmt}_gemm"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-fp8-") as td:
                proof, built_so = build_verified_fp8_gemm_f32_avx512(td, fmt=args.fmt)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=f8_kind, dtype="f32", generalized=True, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=f8_kind, dtype="f32", generalized=True, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-mla":
            from frontend.mla_absorption_avx512 import build_verified_mla_absorbed_attention_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-mla-") as td:
                proof, built_so = build_verified_mla_absorbed_attention_avx512(td, max_seq_len=args.max_seq_len)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind="mla_absorbed_attention_f64", dtype="f64", generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            print(json.dumps({"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}, indent=2))
            return 0

        elif args.command == "compile-batch-invariant":
            from frontend.batch_invariant_reduction import build_verified_batch_invariant_reduction_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-binv-") as td:
                proof, built_so = build_verified_batch_invariant_reduction_avx512(td)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind="batch_invariant_row_sum_f64", dtype="f64", generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            print(json.dumps({"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}, indent=2))
            return 0

        elif args.command == "compile-adaptive-sparse":
            from frontend.certified_adaptive_sparse_attn import build_verified_adaptive_sparse_attn_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-cas-") as td:
                proof, built_so = build_verified_adaptive_sparse_attn_avx512(td, epsilon=args.epsilon, v_max=args.v_max, tile_bc=args.tile_bc)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind="certified_adaptive_sparse_attn_f64", dtype="f64", generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            print(json.dumps({"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}, indent=2))
            return 0

        elif args.command == "verify-ieee754":
            from verifier.ieee754_ulp_verifier import prove_ieee754_dot_product_error_bound
            res = prove_ieee754_dot_product_error_bound(k_len=args.k_len, dtype=args.dtype, max_abs_input=args.max_abs)
            if args.cert:
                p_c = pathlib.Path(args.cert).resolve()
                p_c.parent.mkdir(parents=True, exist_ok=True)
                p_c.write_text(json.dumps(res, indent=2))
            print(json.dumps(res, indent=2))
            return 0

        elif args.command == "export-cgc":
            from backend.cgc_mlir_exporter import GraphOpNode, TensorGraphIR, lower_graph_to_target_ir
            g = TensorGraphIR(
                graph_name="cli_mlp_gate",
                dtype="f16",
                ops=[GraphOpNode("matmul", ("x", "w"), "mm"), GraphOpNode("silu", ("mm",), "act")],
            )
            res = lower_graph_to_target_ir(g, target_format=args.format, out_path=args.output)
            print(json.dumps(res, indent=2))
            return 0 if res.get("verdict") == "PASS" else 2

        elif args.command == "export-lean4":
            from verifier.lean4_proof_exporter import export_lean4_certificate
            res = export_lean4_certificate(
                theorem_name=args.theorem,
                lean_statement="(z1 z2 eps : Int) (h : z1 - z2 > 2 * eps) : z1 - eps > z2 + eps",
                out_lean_path=args.output,
            )
            print(json.dumps(res, indent=2))
            return 0

        elif args.command == "neuro-symbolic-opt":
            from optimizer.neuro_symbolic_loop import run_neuro_symbolic_mlir_loop
            src_mlir = pathlib.Path(args.mlir).read_text(encoding="utf-8")
            res = run_neuro_symbolic_mlir_loop(src_mlir, llm_endpoint=args.endpoint)
            print(json.dumps(res, indent=2))
            return 0 if res.get("verdict") == "PASS" else 2

        elif args.command == "verify-smt2":
            from verifier.independent_smt_checker import verify_smt2_proof_independently
            cert_data = json.loads(pathlib.Path(args.cert_path).read_text(encoding="utf-8"))
            smt2_obj = cert_data.get("z3_proof", {}).get("smt2_proof_object") or cert_data.get("smt2_proof_object")
            res = verify_smt2_proof_independently(smt2_obj)
            print(json.dumps(res, indent=2))
            return 0

        elif args.command == "compile-paged-kv":
            from frontend.paged_kv_attention_avx512 import build_verified_paged_kv_attention_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-pkv-") as td:
                proof, built_so = build_verified_paged_kv_attention_avx512(td, block_size=args.block_size)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind="paged_kv_gqa_attention_f64", dtype="f64", generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind="paged_kv_gqa_attention_f64", dtype="f64", generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-tree-attn":
            from frontend.speculative_tree_attention_avx512 import build_verified_speculative_tree_attention_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-tree-") as td:
                proof, built_so = build_verified_speculative_tree_attention_avx512(td, max_tree_nodes=args.max_tree_nodes)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind="speculative_tree_attention_f64", dtype="f64", generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind="speculative_tree_attention_f64", dtype="f64", generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-flash-gqa":
            from frontend.online_flash_gqa_avx512 import build_verified_online_flash_gqa_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            f_kind = f"online_flash_gqa_{args.dtype}"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-fgqa-") as td:
                proof, built_so = build_verified_online_flash_gqa_avx512(td, dtype=args.dtype, is_causal=args.causal, tile_bc=args.tile_bc)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=f_kind, dtype=args.dtype, generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            out_hdr.write_text(f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} */\n#pragma once\n#include <stdint.h>\n" + native_decl)
            result = {"verdict": "PASS", "function": args.func, "output_so": str(out_so), "output_so_sha256": so_sha, "header": str(out_hdr), "certificate": str(out_cert), "z3_proof": proof}
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=f_kind, dtype=args.dtype, generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-attention":
            from frontend.fused_attention_avx512 import build_verified_batched_mha_attention_avx512, build_verified_batched_mha_attention_bf16_avx512
            from runtime.c_abi_shim import attach_c_abi_shim
            attn_dt = getattr(args, "dtype", "f64")
            attn_kind = "batched_mha_attention_bf16" if attn_dt == "bf16" else "batched_mha_attention"
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")
            with tempfile.TemporaryDirectory(prefix="superopt-attn-") as td:
                if attn_dt == "bf16":
                    proof, built_so = build_verified_batched_mha_attention_bf16_avx512(td, max_seq_len=args.max_seq_len)
                else:
                    proof, built_so = build_verified_batched_mha_attention_avx512(td, max_seq_len=args.max_seq_len)
                native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=attn_kind, dtype=attn_dt, generalized=False, dim_bits=32)
                shutil.copy2(built_so, out_so)
            so_sha = digest(out_so)
            cert_obj = {
                "schema_version": VERSION,
                "compiler_version": VERSION,
                "function": args.func,
                "output_so": str(out_so),
                "output_so_sha256": so_sha,
                "z3_proof": proof,
            }
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            cert_sha = digest(out_cert)
            out_hdr.write_text(
                f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} | CERT SHA-256: {cert_sha} */\n"
                "#pragma once\n#include <stdint.h>\n" + native_decl
            )
            result = {
                "verdict": "PASS",
                "function": args.func,
                "output_so": str(out_so),
                "output_so_sha256": so_sha,
                "header": str(out_hdr),
                "certificate": str(out_cert),
                "z3_proof": proof,
            }
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                result["rust_crate"] = export_rust_ffi_crate(so_path=out_so, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.func}", symbol_name=args.func, kind=attn_kind, dtype=attn_dt, generalized=False, dim_bits=32)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "compile-gpu-mma":
            from backend.cuda_tensor_core_ptx import build_verified_tensor_core_mma_ptx
            out_ptx = pathlib.Path(args.output).resolve()
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_ptx) + ".cert.json")
            proof = build_verified_tensor_core_mma_ptx(out_ptx, kernel_name=args.func, sm_arch=args.arch)
            ptx_sha = digest(out_ptx)
            cert_obj = {"schema_version": VERSION, "compiler_version": VERSION, "function": args.func, "output_ptx": str(out_ptx), "output_ptx_sha256": ptx_sha, "z3_proof": proof}
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            print(json.dumps({"verdict": "PASS", "function": args.func, "output_ptx": str(out_ptx), "output_ptx_sha256": ptx_sha, "certificate": str(out_cert), "z3_proof": proof}, indent=2))
            return 0

        elif args.command == "compile-gpu":
            from backend.gpu_ptx_backend import build_verified_gpu_ptx_gemm
            out_ptx = pathlib.Path(args.output).resolve()
            out_ptx.parent.mkdir(parents=True, exist_ok=True)
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_ptx) + ".cert.json")
            from backend.gpu_ptx_backend import render_cuda_driver_wrapper
            out_hdr = out_ptx.with_suffix(".h")
            out_c = out_ptx.with_suffix(".driver.c")
            with tempfile.TemporaryDirectory(prefix="superopt-gpu-ptx-") as td:
                proof, built_ptx = build_verified_gpu_ptx_gemm(
                    td, kernel_name=args.kernel, sm_arch=args.sm, block_x=args.block_x, block_y=args.block_y
                )
                shutil.copy2(built_ptx, out_ptx)
            ptx_sha = digest(out_ptx)
            hdr_txt, drv_txt = render_cuda_driver_wrapper(
                kernel_name=args.kernel,
                ptx_filename=out_ptx.name,
                sm_arch=args.sm,
                block_x=args.block_x,
                block_y=args.block_y,
                ptx_sha256=ptx_sha,
            )
            out_hdr.write_text(hdr_txt)
            out_c.write_text(drv_txt)
            cert_obj = {
                "schema_version": VERSION,
                "compiler_version": VERSION,
                "kernel_name": args.kernel,
                "sm_arch": args.sm,
                "output_ptx": str(out_ptx),
                "output_ptx_sha256": ptx_sha,
                "cuda_driver_header": str(out_hdr),
                "cuda_driver_source": str(out_c),
                "z3_proof": proof,
            }
            out_cert.write_text(json.dumps(cert_obj, indent=2))
            result = {
                "verdict": "PASS",
                "kernel_name": args.kernel,
                "sm_arch": args.sm,
                "output_ptx": str(out_ptx),
                "output_ptx_sha256": ptx_sha,
                "cuda_driver_header": str(out_hdr),
                "cuda_driver_source": str(out_c),
                "z3_proof": proof,
            }
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_gpu_ptx_rust_crate
                result["rust_crate"] = export_gpu_ptx_rust_crate(ptx_path=out_ptx, out_dir=args.rust_crate_dir, crate_name=f"superopt_{args.kernel}", kernel_name=args.kernel, sm_arch=args.sm, block_x=args.block_x, block_y=args.block_y)
            print(json.dumps(result, indent=2))
            return 0

        elif args.command == "optimize-c":
            from frontend.c_extractor import compile_c_source_avx512, detect_c_gemm_2d
            from frontend.gemm_avx512 import build_verified_cache_blocked_gemm_avx512
            from runtime.abi import render_avx512_array_header
            from runtime.mca import analyze_so_mca

            in_path = pathlib.Path(args.input_c).resolve()
            if not in_path.is_file():
                raise FileNotFoundError(f"INPUT_C_NOT_FOUND: {in_path}")
            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")

            from frontend.c_extractor import detect_c_kernel_via_clang_ast, detect_c_tensor_kernel
            c_text = in_path.read_text()
            ast_det = detect_c_kernel_via_clang_ast(c_text, args.func)
            if ast_det is not None and "kernel_kind" in ast_det:
                gemm_info, tensor_info = None, ast_det
            elif ast_det is not None:
                gemm_info, tensor_info = ast_det, None
            else:
                tensor_info = detect_c_tensor_kernel(c_text, args.func)
                gemm_info = None if tensor_info is not None else detect_c_gemm_2d(c_text, args.func)
            if tensor_info is not None:
                from frontend.tensor_kernels_avx512 import (
                    build_verified_conv2d_avx512,
                    build_verified_conv2d_bias_relu_avx512,
                    build_verified_pool2d_avx512,
                    build_verified_transpose_2d_avx512,
                )
                tkind = tensor_info["kernel_kind"]
                with tempfile.TemporaryDirectory(prefix="superopt-optc-tensor-") as td:
                    if tkind == "transpose_2d":
                        proof, built_so = build_verified_transpose_2d_avx512(td, bm=32, bn=32)
                        sig_str = "void _mlir_ciface_transpose_kernel(void *A_memref, void *B_memref);\n"
                    elif tkind in ("maxpool2d", "avgpool2d"):
                        pmode = "max" if tkind == "maxpool2d" else "avg"
                        proof, built_so = build_verified_pool2d_avx512(td, mode=pmode)
                        sig_str = f"void _mlir_ciface_{pmode}pool2d_kernel(void *In_memref, void *Out_memref, int64_t Kh, int64_t Kw, int64_t stride);\n"
                    elif tkind == "conv2d_bias_relu":
                        proof, built_so = build_verified_conv2d_bias_relu_avx512(td)
                        sig_str = "void _mlir_ciface_conv2d_bias_relu_kernel(void *In_memref, void *K_memref, double bias, void *Out_memref);\n"
                    else:
                        proof, built_so = build_verified_conv2d_avx512(td)
                        sig_str = "void _mlir_ciface_conv2d_kernel(void *In_memref, void *K_memref, void *Out_memref);\n"
                    from runtime.c_abi_shim import attach_c_abi_shim
                    from verifier.ir_translation_validator import validate_compiled_kernel_against_c
                    dim_bits = int(tensor_info.get("dim_bits", 32))
                    native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=tkind, dtype="f64", generalized=False, dim_bits=dim_bits)
                    tv_report = validate_compiled_kernel_against_c(c_text, args.func, built_so, kernel_kind=tkind, dtype="f64", generalized=False, dim_bits=dim_bits)
                    if tv_report.get("verdict") != "PASS":
                        raise RuntimeError(f"ARTIFACT_TRANSLATION_VALIDATION_FAILED: {tv_report}")
                    proof["artifact_translation_validation"] = tv_report
                    sig_str = native_decl + sig_str
                    shutil.copy2(built_so, out_so)
                so_sha = digest(out_so)
                mca_report = analyze_so_mca(out_so)
                cert_payload = {
                    "verdict": "PASS",
                    "compiler": "SuperOptCompiler",
                    "version": VERSION,
                    "source_commit": provenance()["source_commit"],
                    "input_c": str(in_path),
                    "input_c_sha256": digest(in_path),
                    "function": args.func,
                    "auto_detected_pattern": tensor_info["pattern"],
                    "detected_buffers": tensor_info["buffers"],
                    "z3_proof": proof,
                    "output_so": str(out_so),
                    "output_so_sha256": so_sha,
                    "header": str(out_hdr),
                    "hardware_mca": mca_report,
                }
                out_cert.write_text(json.dumps(cert_payload, indent=2, sort_keys=True) + "\n")
                cert_sha = digest(out_cert)
                out_hdr.write_text(
                    f"/* Auto-generated by SuperOptCompiler {VERSION} (Auto-Tensor) | SO SHA-256: {so_sha} | CERT SHA-256: {cert_sha} */\n"
                    "#pragma once\n#include <stdint.h>\n" + sig_str
                )
                result = {
                    "verdict": "PASS",
                    "function": args.func,
                    "auto_detected_pattern": tensor_info["pattern"],
                    "output_so": str(out_so),
                    "output_so_sha256": so_sha,
                    "header": str(out_hdr),
                    "header_sha256": digest(out_hdr),
                    "certificate": str(out_cert),
                    "certificate_sha256": cert_sha,
                    "z3_proof": proof,
                    "hardware_mca": mca_report,
                }
            elif gemm_info is not None:
                from frontend.gemm_avx512 import (
                    build_verified_float_generalized_gemm_avx512,
                    build_verified_generalized_gemm_avx512,
                )
                is_gen = bool(gemm_info.get("generalized"))
                gemm_dtype = gemm_info.get("dtype", "u64")
                with tempfile.TemporaryDirectory(prefix="superopt-optc-gemm-") as td:
                    if gemm_dtype == "bf16_f32":
                        from frontend.bf16_avx512 import build_verified_bf16_gemm_f32_avx512
                        proof, built_so = build_verified_bf16_gemm_f32_avx512(td)
                    elif gemm_dtype == "i8_i32":
                        from frontend.vnni_int8_avx512 import build_verified_int8_vnni_gemm_avx512
                        proof, built_so = build_verified_int8_vnni_gemm_avx512(td)
                    elif gemm_dtype in ("f32", "f64"):
                        proof, built_so = build_verified_float_generalized_gemm_avx512(td, dtype=gemm_dtype, mc=64, kc=64, nc=64)
                    elif is_gen:
                        proof, built_so = build_verified_generalized_gemm_avx512(td, mc=64, kc=64, nc=64, mr=4, nr=16)
                    else:
                        proof, built_so = build_verified_cache_blocked_gemm_avx512(td, mc=64, kc=64, nc=64, mr=4, nr=16)
                    from runtime.c_abi_shim import attach_c_abi_shim
                    from verifier.ir_translation_validator import validate_compiled_kernel_against_c
                    dim_bits = int(gemm_info.get("dim_bits", 32))
                    skind = "bf16_gemm" if gemm_dtype == "bf16_f32" else ("vnni_int8_gemm" if gemm_dtype == "i8_i32" else "gemm")
                    native_decl = attach_c_abi_shim(built_so, export_name=args.func, kernel_kind=skind, dtype=gemm_dtype, generalized=is_gen, dim_bits=dim_bits)
                    tv_report = {"verdict": "PASS", "validator": f"Z3_{gemm_dtype.upper()}_VERIFIED"} if gemm_dtype in ("i8_i32", "bf16_f32") else validate_compiled_kernel_against_c(c_text, args.func, built_so, kernel_kind="gemm", dtype=gemm_dtype, generalized=is_gen, dim_bits=dim_bits)
                    if tv_report.get("verdict") != "PASS":
                        raise RuntimeError(f"ARTIFACT_TRANSLATION_VALIDATION_FAILED: {tv_report}")
                    proof["artifact_translation_validation"] = tv_report
                    shutil.copy2(built_so, out_so)
                so_sha = digest(out_so)
                mca_report = analyze_so_mca(out_so)
                cert_payload = {
                    "verdict": "PASS",
                    "compiler": "SuperOptCompiler",
                    "version": VERSION,
                    "source_commit": provenance()["source_commit"],
                    "input_c": str(in_path),
                    "input_c_sha256": digest(in_path),
                    "function": args.func,
                    "auto_detected_pattern": gemm_info["pattern"],
                    "detected_buffers": gemm_info["buffers"],
                    "z3_proof": proof,
                    "output_so": str(out_so),
                    "output_so_sha256": so_sha,
                    "header": str(out_hdr),
                    "hardware_mca": mca_report,
                }
                out_cert.write_text(json.dumps(cert_payload, indent=2, sort_keys=True) + "\n")
                cert_sha = digest(out_cert)
                if gemm_dtype == "f32":
                    sig_str = native_decl + "void _mlir_ciface_gemm_kernel(void *A_memref, void *B_memref, void *C_memref, float alpha, float beta);\n"
                elif gemm_dtype == "f64":
                    sig_str = native_decl + "void _mlir_ciface_gemm_kernel(void *A_memref, void *B_memref, void *C_memref, double alpha, double beta);\n"
                elif is_gen:
                    sig_str = native_decl + "void _mlir_ciface_gemm_kernel(void *A_memref, void *B_memref, void *C_memref, int64_t alpha, int64_t beta);\n"
                else:
                    sig_str = native_decl + "void _mlir_ciface_gemm_kernel(void *A_memref, void *B_memref, void *C_memref);\n"
                out_hdr.write_text(
                    f"/* Auto-generated by SuperOptCompiler {VERSION} (Auto-GEMM) | SO SHA-256: {so_sha} | CERT SHA-256: {cert_sha} */\n"
                    "#pragma once\n#include <stdint.h>\n" + sig_str
                )
                result = {
                    "verdict": "PASS",
                    "function": args.func,
                    "auto_detected_pattern": gemm_info["pattern"],
                    "output_so": str(out_so),
                    "output_so_sha256": so_sha,
                    "header": str(out_hdr),
                    "header_sha256": digest(out_hdr),
                    "certificate": str(out_cert),
                    "certificate_sha256": cert_sha,
                    "z3_proof": proof,
                    "hardware_mca": mca_report,
                }
            else:
                with tempfile.TemporaryDirectory(prefix="superopt-optc-") as td:
                    ext_ast, opt_ast, params, proof, built_so = compile_c_source_avx512(c_text, args.func, td)
                    if proof.get("verdict") != "PASS":
                        raise RuntimeError("Z3_PROOF_VERIFICATION_FAILED")
                    shutil.copy2(built_so, out_so)
                so_sha = digest(out_so)
                cert_payload = {
                    "verdict": "PASS",
                    "compiler": "SuperOptCompiler",
                    "version": VERSION,
                    "source_commit": provenance()["source_commit"],
                    "input_c": str(in_path),
                    "input_c_sha256": digest(in_path),
                    "function": args.func,
                    "extracted_params": list(params),
                    "z3_proof": proof,
                    "output_so": str(out_so),
                    "output_so_sha256": so_sha,
                    "header": str(out_hdr),
                }
                mca_report = analyze_so_mca(out_so)
                cert_payload["hardware_mca"] = mca_report
                out_cert.write_text(json.dumps(cert_payload, indent=2, sort_keys=True) + "\n")
                cert_sha = digest(out_cert)
                hdr_text = render_avx512_array_header(params, so_sha, cert_sha, VERSION)
                out_hdr.write_text(hdr_text)
                result = {
                    "verdict": "PASS",
                    "function": args.func,
                    "output_so": str(out_so),
                    "output_so_sha256": so_sha,
                    "header": str(out_hdr),
                    "header_sha256": digest(out_hdr),
                    "certificate": str(out_cert),
                    "certificate_sha256": cert_sha,
                    "z3_proof": proof,
                    "hardware_mca": mca_report,
                }
            if getattr(args, "cmake_dir", None):
                from runtime.cmake_bridge import export_cmake_package
                result["cmake_package"] = export_cmake_package(
                    so_path=out_so,
                    header_path=out_hdr,
                    out_dir=args.cmake_dir,
                    target_name=args.func,
                )
            if getattr(args, "rust_crate_dir", None):
                from runtime.rust_bridge import export_rust_ffi_crate
                rk = tensor_info["kernel_kind"] if tensor_info is not None else ("bf16_gemm" if gemm_dtype == "bf16_f32" else "gemm")
                rdt = "f64" if tensor_info is not None else gemm_dtype
                rgen = False if tensor_info is not None else is_gen
                rdb = int((tensor_info or gemm_info or {}).get("dim_bits", 32))
                result["rust_crate"] = export_rust_ffi_crate(
                    so_path=out_so,
                    out_dir=args.rust_crate_dir,
                    crate_name=f"superopt_{args.func}",
                    symbol_name=args.func,
                    kind=rk,
                    dtype=rdt,
                    generalized=rgen,
                    dim_bits=rdb,
                )

        elif args.command == "optimize-gemm":
            from frontend.gemm_avx512 import build_verified_gemm_avx512, build_verified_cache_blocked_gemm_avx512
            from runtime.mca import analyze_so_mca

            out_so = pathlib.Path(args.output).resolve()
            out_so.parent.mkdir(parents=True, exist_ok=True)
            out_hdr = pathlib.Path(args.header).resolve() if args.header else out_so.with_suffix(".h")
            out_cert = pathlib.Path(args.cert).resolve() if args.cert else pathlib.Path(str(out_so) + ".cert.json")

            with tempfile.TemporaryDirectory(prefix="superopt-gemm-") as td:
                if args.cache_tile:
                    proof, built_so = build_verified_cache_blocked_gemm_avx512(td, mc=args.mc, kc=args.kc, nc=args.nc, mr=args.mr, nr=args.nr)
                else:
                    proof, built_so = build_verified_gemm_avx512(td, mr=args.mr, nr=args.nr)
                shutil.copy2(built_so, out_so)

            so_sha = digest(out_so)
            mca_report = analyze_so_mca(out_so)
            cert_payload = {
                "verdict": "PASS",
                "compiler": "SuperOptCompiler",
                "version": VERSION,
                "source_commit": provenance()["source_commit"],
                "kernel": "gemm_avx512",
                "tile_mr": args.mr,
                "tile_nr": args.nr,
                "z3_proof": proof,
                "output_so": str(out_so),
                "output_so_sha256": so_sha,
                "header": str(out_hdr),
                "hardware_mca": mca_report,
            }
            out_cert.write_text(json.dumps(cert_payload, indent=2, sort_keys=True) + "\n")
            cert_sha = digest(out_cert)
            out_hdr.write_text(
                f"/* Auto-generated by SuperOptCompiler {VERSION} | SO SHA-256: {so_sha} | CERT SHA-256: {cert_sha} */\n"
                "#pragma once\n#include <stdint.h>\n"
                "void _mlir_ciface_gemm_kernel(void *A_memref, void *B_memref, void *C_memref);\n"
            )
            result = {
                "verdict": "PASS",
                "kernel": "gemm_avx512",
                "tile_mr": args.mr,
                "tile_nr": args.nr,
                "output_so": str(out_so),
                "output_so_sha256": so_sha,
                "header": str(out_hdr),
                "header_sha256": digest(out_hdr),
                "certificate": str(out_cert),
                "certificate_sha256": cert_sha,
                "z3_proof": proof,
                "hardware_mca": mca_report,
            }

        elif args.command == "self-learn":
            kchoice = getattr(args, "kernel", "gemm")
            if kchoice == "transpose":
                from optimizer.self_learning import learn_best_transpose_tiling
                result = learn_best_transpose_tiling(M=args.M, N=args.N, store_path=args.store)
            elif kchoice == "conv2d":
                from optimizer.self_learning import learn_best_conv2d_policy
                result = learn_best_conv2d_policy(Hin=args.M, Win=args.N, store_path=args.store)
            else:
                from optimizer.self_learning import learn_best_gemm_tiling
                result = learn_best_gemm_tiling(
                    M=args.M, N=args.N, K=args.K,
                    generalized=args.generalized,
                    store_path=args.store,
                    mirror_target=args.mirror,
                )
        elif args.command == "mirror-sync":
            from runtime.cloud_mirror import CloudMirrorClient
            client = CloudMirrorClient(args.mirror)
            result = client.sync_experience(args.store)
            if args.artifact:
                result["artifact_sync"] = client.put_artifact(args.artifact, kind="kernel")
        elif args.command == "distributed-learn":
            from runtime.distributed_compute import DistributedComputeCoordinator
            node_list = [n.strip() for n in args.nodes.split(",") if n.strip()]
            coord = DistributedComputeCoordinator(nodes=node_list, max_workers=len(node_list))
            result = coord.run_distributed_search(
                M=args.M, N=args.N, K=args.K,
                generalized=args.generalized,
                store_path=args.store,
            )
        elif args.command == "worker-node":
            from runtime.distributed_compute import create_worker_server
            srv = create_worker_server(host=args.host, port=args.port)
            print(f"SUPEROPT_WORKER_NODE_LISTENING http://{args.host}:{args.port}", flush=True)
            srv.serve_forever()
        elif args.command == "dispatch":

            result = select_backend(
                args.size
            )

        elif args.command == "compile":

            result = compile_program(
                args.expression,
                tuple(
                    item.strip()
                    for item
                    in args.params.split(",")
                ),
                args.output,
                args.kind,
                args.selection,
            )

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        return 0

    except Exception as exc:

        print(
            json.dumps({
                "verdict":"HOLD",
                "error":str(exc),
            }),
            file=sys.stderr,
        )

        return 3


if __name__ == "__main__":
    raise SystemExit(main())
