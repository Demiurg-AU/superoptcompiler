# SuperOptCompiler (`v2.2.0`) — Proof-Carrying Adaptive ML & LLM Compiler

Formally verified MLIR/LLVM superoptimizing compiler (`Z3` + `Alive2` + `SMT-LIB2`) targeting CPU (`AVX-512` / `VNNI`) and GPU (`NVIDIA CUDA PTX` + `Tensor Cores`) with native `.so`, `.h`, **Rust FFI**, **PyTorch (`@superopt.compile`)**, and **Safetensors** support.

## What's Inside (`v0.1.0` – `v2.2.0`)
* **Neuro-Symbolic Loop (`neuro-symbolic-opt`, `v2.2.0`):** Filters LLM-proposed MLIR rewrites via `Alive2` + `Z3` counterexamples.
* **Safetensors & PyTorch Runtime (`v2.0.0` – `v2.1.0`):** `@superopt.compile`, `superopt_torch_backend`, and `VerifiedSafetensorsLLMEngine` with token-level *Argmax-Preservation*.
* **IEEE-754 ULP & CUDA Tensor Cores (`v1.6.0` – `v1.7.0`):** `verify-ieee754` (`QF_FP` + Higham ULP bounds) and `compile-gpu-mma` (`mma.sync.aligned.m16n8k16` + `.shared` memory).
* **Certified Adaptive Execution (`v1.1.0` – `v1.5.0`):** `verify-smt2`, `compile-adaptive-sparse`, `VerifiedTransactionalKVCache`, `compile-mla`, `compile-batch-invariant`, `compile-tree-attn`, `compile-hadamard-mxfp4`, and `compile-paged-kv`.
