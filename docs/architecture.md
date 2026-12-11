# SuperOptCompiler (v0.34.0) — Local-First Verified Build OS

## 1. Core Principles (Project Repository Constitution)
* **Local-First Execution:** The compiler, Z3 theorem prover, Alive2 equivalence checker, and LLVM/MLIR 22 pipeline execute locally on the user's machine. External networks are strictly optional accelerators.
* **Mathematical Soundness Gate:** No optimized kernel or learned tile policy is accepted unless formally proven equivalent in Z3 (ring \(\mathbb{Z}/2^{64}\mathbb{Z}\)) and/or Alive2.
* **Deterministic Provenance:** Tool binaries, lockfiles (`Cargo.lock`, `requirements.hashed.lock`), and experience records are pinned via SHA-256 (`DISTRIBUTION.json` and `entry_sha256`).

## 2. System Architecture
```text
superoptcompiler/
├── frontend/          # C pattern extraction & MLIR/AVX-512 kernel emission (GEMM & Generalized alpha/beta GEMM)
├── optimizer/         # K3 Z3-gated local self-learning tile policy optimizer (llvm-mca-22 + CLOCK_MONOTONIC_RAW)
├── verifier/          # Formal verification gates (Z3 bit-vector proofs, Alive2, IR & binary contracts)
├── runtime/           # CLI, Local-First Cloud Mirror (Phase 4), Zero-Trust Distributed Compute (Phase 5)
├── engine/egraph/     # Rust egglog equality saturation engine
└── docs/              # Architecture & specification ledger
```

## 3. CLI Reference (v0.33.0 – v0.34.0)
* **Auto-Vectorized C Compilation (`optimize-c`):**
  Detects standard ($C = A \cdot B$) and generalized ($C = \alpha(A \cdot B) + \beta C$) 2D `uint64_t` GEMM loops, proves equivalence in Z3, and emits cache-blocked 4x16 AVX-512 shared libraries (`.so`) with C headers (`.h`).
* **K3 Local Self-Learning (`self-learn`):**
  ```bash
  .venv/bin/python -m runtime.cli self-learn --M 128 --N 128 --K 128 --generalized
  ```
  Evaluates cache-tile candidates $(M_c, K_c, N_c)$ gated by Z3, ranks them using `CLOCK_MONOTONIC_RAW` median latency and `llvm-mca-22` IPC, and appends SHA-256 stamped records to `self_learning_experience.jsonl`.
* **Phase 4 — Local-First Cloud Mirror (`mirror-sync`):**
  ```bash
  .venv/bin/python -m runtime.cli mirror-sync --mirror /path/to/mirror --artifact kernel.so
  ```
  Content-addressed (`objects/<kind>/<prefix>/<sha256>`) artifact store and bidirectional JSONL experience merger with automatic `LOCAL_ONLY_FALLBACK`.
* **Phase 5 — Zero-Trust Distributed Compute (`worker-node` & `distributed-learn`):**
  ```bash
  .venv/bin/python -m runtime.cli worker-node --host 127.0.0.1 --port 8765
  .venv/bin/python -m runtime.cli distributed-learn --M 128 --N 128 --K 128 --nodes local://w0,http://127.0.0.1:8765
  ```
  Partitions tile search across local and remote HTTP worker nodes, rejecting tampered payloads via local Z3/SHA-256 verification.

## 4. Release v0.35.0 Additions (CMake/vcpkg Bridge & IEEE-754 Float GEMM)
* **CMake & vcpkg Package Export (`--cmake-dir`):**
  ```bash
  .venv/bin/python -m runtime.cli optimize-c kernel.c --func dgemm_ab -o build/dgemm.so --cmake-dir build/cmake_pkg
  ```
  Generates `SuperOptKernelsConfig.cmake`, `SuperOptKernelsConfigVersion.cmake`, and `vcpkg.json` with SHA-256 provenance for `find_package(SuperOptKernels REQUIRED)`.
* **Z3 IEEE-754 Bit-Exact Floating-Point GEMM (`f32` / `f64`):**
  Supports `float` (`4x32` AVX-512) and `double` (`4x16` AVX-512) generalized GEMM \(C = \alpha(A \cdot B) + \beta C\) verified in Z3 (`z3.FP` RNE).

## 5. Release v0.36.0 Additions (Verified 2D Transpose & Conv2D AVX-512 Kernels)
* **Cache-Tiled 2D Transpose (`transpose_2d`):** Z3-proven coordinate bijection and collision-free cache blocking (`16x16` tiles) for `B[j, i] = A[i, j]`.
* **IEEE-754 2D Valid Convolution (`conv2d`):** Z3-proven bounds safety and bit-exact IEEE-754 SIMD accumulation across output width (`vector<8xf64>` AVX-512), auto-detected in `optimize-c` with `--cmake-dir` support.

## 6. Release v0.37.0 Additions (8x8 ZMM Transpose, 2D Pooling & K3 Tensor Self-Learning)
* **In-Register 8x8 ZMM AVX-512 Transpose (`vector.transpose`):** Achieves **24.12 GB/s** on 512x512 `f64` matrices (3.25x faster than scalar-tiled transpose) with Z3 coordinate bijection and involution proofs.
* **Z3-Verified 2D Pooling (`MaxPool2D` / `AvgPool2D`):** Bit-exact IEEE-754 SIMD reductions (`vector<8xf64>`) with stride-1 vector fast paths, strided/tail fallbacks, and auto-detection in `optimize-c`.
* **K3 Self-Learning for Tensor Kernels (`self-learn --kernel {gemm,transpose,conv2d}`):** Hardware-guided tile optimization across GEMM, Transpose, and Conv2D kernels.

## 7. Release v0.38.0 Additions (Operator Fusion, Z3 Race-Free Parallel GEMM & Rust FFI Crates)
* **Single-Pass Operator Fusion (`Conv2D + Bias + ReLU`):** Fuses 2D convolution, bias addition, and ReLU activation inside ZMM registers (`vector<8xf64>`) with Z3 IEEE-754 bit-exact equivalence proofs.
* **Z3 Race-Free Multi-Threaded GEMM (`runtime/parallel_gemm.py`):** Formally proves disjoint row-slice write safety in Z3 and scales AVX-512 GEMM across OS threads via GIL-released `ctypes` calls.
* **Safe Rust FFI Crate Generator (`--rust-crate-dir`):** Exports standalone `Cargo.toml` + `build.rs` + `src/lib.rs` wrappers with SHA-256 provenance verification.

## 8. Release v0.39.0 Additions (Engineering Audit Remediation)
* **Exact IEEE-754 Schedule Alignment (`TASK-01`):** Z3 proof (`prove_float_generalized_gemm`) aligned bit-for-bit (`0 ULP`) with the `(C*beta) + alpha*(A*B)` AVX-512 schedule for `K <= kc`.
* **Native C-ABI Wrapper (`TASK-02`, `runtime/c_abi_shim.py`):** Exposes original C pointer signatures directly in compiled `.so` and `.h` artifacts, hiding MLIR `MemRef2D` internals.
* **Clang 22 AST JSON Inspector (`TASK-03`):** Replaces fragile regex extraction with semantic AST inspection (`clang-22 -Xclang -ast-dump=json`).
* **Artifact Bounded Translation Validator (`TASK-04`, `verifier/ir_translation_validator.py`):** Verifies the actual compiled `.so` against `clang-22 -O0` across boundary and tail shapes before certification.
* **Z3-Verified B-Panel Packing (`TASK-05`):** Adds contiguous 64-byte-aligned L1 micro-panel packing (`pack_B`) with formal bijection proof.

## 9. Release v0.40.0 Additions (Round-2 Audit Remediation & 8x16 ZMM Packed-A+B)
* **Clang 22 AST Dispatch & 32/64-bit Dimension ABI (`R2-TASK-01`):** Activates `detect_c_kernel_via_clang_ast` in `optimize-c` with automatic `int` (`i32`) vs `int64_t`/`size_t` (`i64`) C-ABI generation.
* **Unified Native-ABI Rust FFI Generator (`R2-TASK-02`):** Exports standalone Rust FFI crates across `u64`/`f32`/`f64` and tensor kernels directly over native C-ABI symbols.
* **Cross-Tile Boundary Translation Validation (`R2-TASK-03`):** Extends differential validation beyond `kc=128` (`131x135x133`) to verify L1/L2 tile transitions.
* **8x16 ZMM Packed-A+B Parallel GEMM (`R2-TASK-04`):** Implements 16-accumulator (`8x16` ZMM) micro-kernel with L1 `pack_A + pack_B` (`64 KB` stack budget) scaling to **99.35 GF/s** across 8 OS threads.

## 10. Release v0.41.0 Additions (Section C Closure)
* Vectorized 8x8 ZMM Pack-A Transpose (>100.17 GF/s on 8 threads) & ParametricAvx512Builder 3D Batched GEMM.

## 11. Release v0.42.0 Additions (Z3-Verified INT8 AVX-512 VNNI Quantized GEMM)
* Adds `frontend/vnni_int8_avx512.py` (`INT8 -> INT32` quantized matrix multiplication at **64.20 GOPS** on 1 thread) with Z3 `BitVec` overflow-freedom proof (`K <= 131071`) and native C-ABI integration.

## 12. Release v0.43.0 Additions (Z3-Verified Fused Single-Pass Safe Self-Attention)
* Adds frontend/fused_attention_avx512.py (Q * K^T -> Scale -> Safe Softmax -> V) with Z3 overflow-freedom & shift-invariance proof.

## 13. Release v0.44.0 Additions (Z3-Verified GPU / CUDA PTX Backend)
* Adds `backend/gpu_ptx_backend.py` (`nvptx64-nvidia-cuda` PTX ISA generation via `llc-22 -march=nvptx64`) with Z3 formal proofs of 2D grid out-of-bounds freedom and write-race freedom.

## 14. Release v0.45.0 Additions (Z3-Verified BF16 AVX-512 GEMM & CLI Batched Multi-Head Attention)
* Adds frontend/bf16_avx512.py (bf16 -> f32 AVX-512 GEMM with Z3 bit-embedding proof) and compile-attention CLI command for 3D Batched Multi-Head Self-Attention with native C-ABI.

## 15. Release v0.46.0 Additions (CLI compile-bf16, optimize-c BF16 Autodetect & Rust FFI for Attention/GPU)
 Adds compile-bf16 CLI subcommand, bf16 autodetect in optimize-c, and Rust FFI crate exporters for bf16_gemm, batched_mha_attention, and NVIDIA PTX kernels.

## 16. Release v0.47.0 Additions (Z3-Verified BF16 Batched Multi-Head Self-Attention)
 Adds batched_mha_fused_attention_bf16 (memref<?x?x?xbf16> with 16-lane f32 Safe Softmax accumulation, CLI compile-attention --dtype bf16, native uint16_t* C-ABI, and Rust FFI).

## 17. Release v0.48.0 Additions (Z3-Verified Fused RMSNorm & LayerNorm on f64 and bf16)
 Adds frontend/fused_norm_avx512.py (rmsnorm and layernorm on f64 and bf16 with Z3 eps > 0 division-by-zero freedom proof), CLI compile-norm, native C-ABI, and Rust FFI.

## 18. Release v0.49.0 Additions (Z3-Verified Fused SwiGLU & GeGLU Gated MLP on f64 and bf16)
* Adds frontend/fused_mlp_avx512.py (swiglu and geglu on f64 and bf16 with Z3 activation boundedness proof), CLI compile-mlp, native C-ABI, and Rust FFI.

## 19. Release v0.50.0 Additions (Z3-Verified 1-Pass Online-Tiled Causal GQA Flash-Attention)
 Adds frontend/online_flash_gqa_avx512.py (1-pass Online Softmax tile-merge with O(1) sequence memory, Grouped-Query Attention, Causal Masking, Z3 tile-merge/GQA/causal proofs, CLI compile-flash-gqa, 4D C-ABI, and Rust FFI).

## 20. Release v0.51.0 Additions (Z3-Verified 4D RoPE Isometry & OCP FP8 E4M3/E5M2 Dequant-GEMM)
* Adds `frontend/rope_avx512.py` (4D Rotary Position Embeddings with Z3 L2-norm isometry proof) and `frontend/fp8_avx512.py` (OCP FP8 E4M3/E5M2 -> FP32 AVX-512 GEMM with Z3 finiteness & NaN-exclusion proof), CLI `compile-rope`/`compile-fp8`, C-ABI, and Rust FFI.

## 21. Release v1.0.0 Milestone (Complete Z3 + Alive2 Verified LLM & Tensor Compiler Stack)
* End-to-end verified LLM decoder layer (`RMSNorm -> 4D RoPE -> Online Causal GQA Flash-Attention -> RMSNorm -> SwiGLU MLP`) alongside FP64 (100.17 GF/s), INT8 VNNI (64.20 GOPS), BF16, OCP FP8 (E4M3/E5M2), NVIDIA CUDA PTX, C-ABI, CMake/vcpkg, and Rust FFI.

## 22. Release v1.1.0 Additions (Proof-Carrying Speculative Tree Attention for EAGLE-3 / Medusa)
 Adds frontend/speculative_tree_attention_avx512.py with Z3 formal verification of speculative tree masks (reflexivity, anti-future/sibling leakage, and ancestor transitivity), CLI compile-tree-attn, C-ABI, and Rust FFI with runtime leak guard.

## 23. Release v1.2.0 Additions (Z3-Verified Online Hadamard / SpinQuant Rotation & OCP MXFP4 4-Bit GEMM)
* Adds `frontend/hadamard_mxfp4_avx512.py` (normalized Fast Walsh-Hadamard Transform with Z3 L2-orthogonality & outlier-suppression proofs + packed 4-bit OCP MXFP4 E2M1 GEMM), CLI `compile-hadamard-mxfp4`, C-ABI, and Rust FFI.

## 24. Release v1.3.0 Additions (Proof-Carrying Paged KV-Cache GQA Attention)
* Adds `frontend/paged_kv_attention_avx512.py` (vLLM/SGLang-style Paged KV-Cache GQA decode attention with Z3 formal verification of page-offset bounds, physical pool bounds, and cross-request page isolation), CLI `compile-paged-kv`, C-ABI, and Rust FFI with runtime page-collision guard.

## 25. Release v1.4.0 Additions (Certified Adaptive Execution: Independent SMT2 Verifier, Adaptive Block-Sparse Attention & Transactional CoW KV-Cache)
* Adds `verifier/independent_smt_checker.py` (SMT-LIB2 proof object export + isolated solver verification), `frontend/certified_adaptive_sparse_attn.py` (`2*V_max*delta <= eps` truncation bound, dense fallback, and `z_(1)-z_(2) > 2*eps` Argmax-Preservation gate), and `frontend/transactional_kv_cache.py` (`BEGIN/FORK/WRITE/COMMIT/ROLLBACK/RECLAIM` Copy-on-Write KV-cache).

## 26. Release v1.5.0 Additions (Proof-Carrying DeepSeek MLA Weight Absorption & Batch-Invariant Deterministic Reduction)
* Adds frontend/mla_absorption_avx512.py (bilinear absorption of W_uk into Q directly in compressed latent space d_c with Z3+SMT2 proof) and frontend/batch_invariant_reduction.py (0-ULP bitwise IEEE-754 batch-size invariant reduction).
