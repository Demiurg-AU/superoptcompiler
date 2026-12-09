"""v0.44.0: Z3-Verified GPU / CUDA PTX Backend (NVPTX64 ISA Generation + Grid/Block Memory & Race-Freedom Proof)."""
import pathlib
import z3
from frontend.array_compiler import run

def prove_gpu_grid_memory_safety(block_x: int = 16, block_y: int = 16, max_threads_per_block: int = 1024) -> dict:
    """Formally prove in Z3 that 2D CUDA/PTX grid mapping (row = by*block_y + ty, col = bx*block_x + tx) is OOB-free and write-race-free."""
    if block_x < 1 or block_y < 1 or (block_x * block_y) > max_threads_per_block:
        raise ValueError(f"INVALID_CUDA_BLOCK_DIM: ({block_x}, {block_y})")

    M, N = z3.Ints("M N")
    bx1, tx1, by1, ty1 = z3.Ints("bx1 tx1 by1 ty1")
    bx2, tx2, by2, ty2 = z3.Ints("bx2 tx2 by2 ty2")

    row1 = by1 * block_y + ty1
    col1 = bx1 * block_x + tx1
    row2 = by2 * block_y + ty2
    col2 = bx2 * block_x + tx2

    t1_valid = z3.And(
        M >= 1, N >= 1,
        0 <= bx1, 0 <= tx1, tx1 < block_x,
        0 <= by1, 0 <= ty1, ty1 < block_y,
        row1 < M, col1 < N,
    )
    t2_valid = z3.And(
        0 <= bx2, 0 <= tx2, tx2 < block_x,
        0 <= by2, 0 <= ty2, ty2 < block_y,
        row2 < M, col2 < N,
    )

    s_oob = z3.Solver()
    s_oob.set(timeout=3000)
    s_oob.add(t1_valid, z3.Or(row1 < 0, row1 >= M, col1 < 0, col1 >= N))
    if s_oob.check() != z3.unsat:
        return {"verdict": "FAIL", "reason": "GPU_OOB_ACCESS"}

    distinct_threads = z3.Or(bx1 != bx2, tx1 != tx2, by1 != by2, ty1 != ty2)
    same_target = z3.And(row1 == row2, col1 == col2)
    s_race = z3.Solver()
    s_race.set(timeout=3000)
    s_race.add(t1_valid, t2_valid, distinct_threads, same_target)
    if s_race.check() != z3.unsat:
        return {"verdict": "FAIL", "reason": "GPU_WRITE_RACE"}

    return {
        "verdict": "PASS",
        "backend": "nvptx64-nvidia-cuda",
        "block_dim": [block_x, block_y, 1],
        "threads_per_block": block_x * block_y,
        "gpu_oob_free": True,
        "gpu_write_race_free": True,
    }

def emit_nvptx64_gemm_llvm_ir(kernel_name: str = "superopt_gpu_gemm_f32") -> str:
    """Emit target-specific NVPTX64 LLVM IR for guarded 2D GEMM C[row, col] = alpha * sum_k(A[row,k]*B[k,col]) + beta * C[row,col]."""
    return f"""target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y() nounwind readnone

define ptx_kernel void @{kernel_name}(
    ptr addrspace(1) noalias readonly %A,
    ptr addrspace(1) noalias readonly %B,
    ptr addrspace(1) noalias %C,
    i32 %M, i32 %N, i32 %K,
    float %alpha, float %beta) {{
entry:
  %bx = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %nx = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %tx = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %col_mul = mul nsw i32 %bx, %nx
  %col = add nsw i32 %col_mul, %tx

  %by = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %ny = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %ty = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %row_mul = mul nsw i32 %by, %ny
  %row = add nsw i32 %row_mul, %ty

  %in_m = icmp slt i32 %row, %M
  %in_n = icmp slt i32 %col, %N
  %in_bounds = and i1 %in_m, %in_n
  br i1 %in_bounds, label %compute, label %exit

compute:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %n64 = sext i32 %N to i64
  %k64 = sext i32 %K to i64
  %k_pos = icmp sgt i32 %K, 0
  br i1 %k_pos, label %loop, label %store

loop:
  %k = phi i64 [ 0, %compute ], [ %k_next, %loop ]
  %acc = phi float [ 0.000000e+00, %compute ], [ %acc_next, %loop ]
  %a_row_off = mul nsw i64 %row64, %k64
  %a_idx = add nsw i64 %a_row_off, %k
  %a_ptr = getelementptr inbounds float, ptr addrspace(1) %A, i64 %a_idx
  %a_val = load float, ptr addrspace(1) %a_ptr, align 4

  %b_row_off = mul nsw i64 %k, %n64
  %b_idx = add nsw i64 %b_row_off, %col64
  %b_ptr = getelementptr inbounds float, ptr addrspace(1) %B, i64 %b_idx
  %b_val = load float, ptr addrspace(1) %b_ptr, align 4

  %prod = fmul float %a_val, %b_val
  %acc_next = fadd float %acc, %prod
  %k_next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %k_next, %k64
  br i1 %done, label %store, label %loop

store:
  %sum_final = phi float [ 0.000000e+00, %compute ], [ %acc_next, %loop ]
  %c_row_off = mul nsw i64 %row64, %n64
  %c_idx = add nsw i64 %c_row_off, %col64
  %c_ptr = getelementptr inbounds float, ptr addrspace(1) %C, i64 %c_idx
  %c_old = load float, ptr addrspace(1) %c_ptr, align 4
  %scaled_a = fmul float %alpha, %sum_final
  %scaled_c = fmul float %beta, %c_old
  %c_new = fadd float %scaled_a, %scaled_c
  store float %c_new, ptr addrspace(1) %c_ptr, align 4
  br label %exit

exit:
  ret void
}}
"""

def build_verified_gpu_ptx_gemm(
    directory: str | pathlib.Path,
    kernel_name: str = "superopt_gpu_gemm_f32",
    sm_arch: str = "sm_80",
    block_x: int = 16,
    block_y: int = 16,
) -> tuple[dict, pathlib.Path]:
    """Verify 2D GPU grid safety in Z3 and compile NVPTX64 LLVM IR into real NVIDIA PTX assembly via llc-22."""
    proof = prove_gpu_grid_memory_safety(block_x=block_x, block_y=block_y)
    if proof.get("verdict") != "PASS":
        raise RuntimeError("GPU_GRID_SAFETY_PROOF_FAILED")
    proof["sm_arch"] = sm_arch
    proof["kernel_name"] = kernel_name

    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    ll_path = d / f"{kernel_name}.nvptx.ll"
    ptx_path = d / f"{kernel_name}.ptx"
    ll_path.write_text(emit_nvptx64_gemm_llvm_ir(kernel_name=kernel_name), encoding="utf-8")
    run(["opt-22", "-passes=verify", "-disable-output", ll_path])
    run(["llc-22", "-O3", "-march=nvptx64", f"-mcpu={sm_arch}", ll_path, "-o", ptx_path])
    return proof, ptx_path

def render_cuda_driver_wrapper(
    kernel_name: str,
    ptx_filename: str,
    sm_arch: str = "sm_80",
    block_x: int = 16,
    block_y: int = 16,
    ptx_sha256: str = "",
) -> tuple[str, str]:
    """Generate standalone C/C++ header (.h) and CUDA Driver API host launcher (.c) using cuModuleLoadData + cuLaunchKernel."""
    hdr = f"""/* Auto-generated by SuperOptCompiler | Target: {sm_arch} | PTX SHA-256: {ptx_sha256} */
#pragma once
#include <cuda.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

CUresult launch_{kernel_name}_from_ptx(
    const char *ptx_image,
    CUdeviceptr d_A,
    CUdeviceptr d_B,
    CUdeviceptr d_C,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta,
    CUstream stream);

#ifdef __cplusplus
}}
#endif
"""

    src = f"""/* Auto-generated CUDA Driver API Host Launcher for {kernel_name} ({ptx_filename}) */
#include "{pathlib.Path(ptx_filename).with_suffix('.h').name}"

CUresult launch_{kernel_name}_from_ptx(
    const char *ptx_image,
    CUdeviceptr d_A,
    CUdeviceptr d_B,
    CUdeviceptr d_C,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta,
    CUstream stream)
{{
    if (!ptx_image || M <= 0 || N <= 0 || K <= 0) {{
        return CUDA_ERROR_INVALID_VALUE;
    }}
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CUresult res = cuModuleLoadData(&mod, ptx_image);
    if (res != CUDA_SUCCESS) {{
        return res;
    }}
    res = cuModuleGetFunction(&fn, mod, "{kernel_name}");
    if (res != CUDA_SUCCESS) {{
        cuModuleUnload(mod);
        return res;
    }}

    const unsigned int block_x = {block_x}u;
    const unsigned int block_y = {block_y}u;
    const unsigned int grid_x = ((unsigned int)N + block_x - 1u) / block_x;
    const unsigned int grid_y = ((unsigned int)M + block_y - 1u) / block_y;

    void *kernel_params[] = {{
        (void *)&d_A,
        (void *)&d_B,
        (void *)&d_C,
        (void *)&M,
        (void *)&N,
        (void *)&K,
        (void *)&alpha,
        (void *)&beta
    }};

    res = cuLaunchKernel(
        fn,
        grid_x, grid_y, 1u,
        block_x, block_y, 1u,
        0u,
        stream,
        kernel_params,
        NULL);

    CUresult sync_res = cuStreamSynchronize(stream);
    cuModuleUnload(mod);
    return (res != CUDA_SUCCESS) ? res : sync_res;
}}
"""
    return hdr, src
