# SuperOptCompiler (`v1.5.0`) — Proof-Carrying Adaptive ML & LLM Compiler

**SuperOptCompiler** is a formally verified MLIR/LLVM superoptimizing compiler for CPU (`AVX-512` / `VNNI`) and GPU (`NVIDIA CUDA PTX`) that generates native `.so` shared libraries, C headers (`.h`), safe **Rust FFI** crates (`--rust-crate-dir`), and **independently verifiable SMT-LIB2 proof certificates** (`.cert.json`).

## Key Capabilities (`v0.1.0` – `v1.5.0`)

1. **Certified Adaptive Execution (`v1.4.0` – `v1.5.0`):**
   * **Independent SMT-LIB2 Proof Verifier (`verify-smt2`):** Exports self-contained SMT2 proof objects and verifies them in an isolated solver environment (`cvc5` / isolated Z3 process).
   * **Certified Adaptive Block-Sparse Attention (`compile-adaptive-sparse`):** Prunes KV tiles under the analytical truncation bound $2 V_{\max} \delta \le \varepsilon$ with automatic dense fallback and **Argmax-Preservation** ($z_{(1)} - z_{(2)} > 2\varepsilon$).
   * **Transactional Copy-on-Write Paged KV-Cache (`frontend/transactional_kv_cache.py`):** Supports `BEGIN / FORK / WRITE / COMMIT / ROLLBACK / RECLAIM` with shared prefix reads (`refcount >= 1`), exclusive CoW writes (`refcount == 1`), and $\text{rollback}(\text{fork}(S)) = S$.
   * **DeepSeek MLA Weight Absorption (`compile-mla`) & 0-ULP Batch-Invariant Reduction (`compile-batch-invariant`):** Absorbs $W^{UK}$ into $Q$ in compressed latent space $d_c$ and guarantees bitwise IEEE-754 batch invariance.
2. **Frontier LLM Inference Kernels (`v1.1.0` – `v1.3.0`):**
   * **Speculative Tree Attention (`compile-tree-attn`):** Parallel EAGLE-3 / Medusa tree verification with Z3 anti-leakage and transitivity proofs.
   * **Online Hadamard / SpinQuant Rotation + OCP MXFP4 E2M1 4-Bit GEMM (`compile-hadamard-mxfp4`):** Z3-proven orthogonal FWHT outlier suppression and packed 4-bit GEMM.
   * **Proof-Carrying Paged KV-Cache GQA Attention (`compile-paged-kv`):** Multi-tenant paged decode attention with physical pool bounds and cross-request isolation proofs.
3. **Core Verified Transformer & Tensor Stack (`v0.1.0` – `v1.0.0`):**
   * **GEMM:** `FP64` (up to `100.17 GF/s` on 8 threads), `INT8 -> INT32` VNNI (`64.20 GOPS`), `BF16 -> FP32` (`compile-bf16`), and `OCP FP8 E4M3/E5M2 -> FP32` (`compile-fp8`).
   * **Transformer Layers:** 1-pass `Online-Tiled Causal GQA Flash-Attention` (`compile-flash-gqa`), `Fused RMSNorm / LayerNorm` (`compile-norm`), `4D RoPE` (`compile-rope`), and `Fused SwiGLU / GeGLU MLP` (`compile-mlp`).
   * **GPU & Packaging:** `NVIDIA CUDA PTX` + CUDA Driver API launcher (`compile-gpu`), `CMake / vcpkg`, and automated **Rust FFI** crate generation.
