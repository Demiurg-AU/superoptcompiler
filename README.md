# SuperOptCompiler (`v2.4.0`) — Proof-Carrying Adaptive ML & LLM Compiler

Formally verified MLIR/LLVM superoptimizing compiler (`Lean 4.36` + `Z3` + `Alive2` + `SMT-LIB2`) with universal export to **Microsoft CGC Input IR (`cgc.partition`)** and **OpenXLA StableHLO**, **TENSAT CSE ILP extraction**, **Contention-Aware Memory Planning**, **PyTorch (`@superopt.compile`)**, and **CUDA Tensor Core PTX**.

## Key Modules (`v0.1.0` – `v2.4.0`)
* **Universal IR & Partition Export (`export-cgc`, `v2.4.0`):** Exports verified partitions (`cgc.partition` / `StableHLO`) with Z3 symbolic shape guards (`MMA` vs `tail-peeling` fallback), `Lean 4.36` theorems, and `SMT-LIB2` SHA-256 bindings.
* **CSE ILP Extractor & Contention-Aware Memory (`optimizer/cse_ilp_extractor.py`, `v2.4.0`):** Exact `Z3 Optimize` DAG extraction with hardware fusion exchange and disjoint `ByteRange` memory planning.
* **Lean 4 Certificates & Hydra Rule Generalizer (`export-lean4`, `v2.3.0`):** Kernel-typechecked Lean 4 theorems and `QF_BV` rule generalization.
* **Neuro-Symbolic Loop, Safetensors & PyTorch (`v2.0.0` – `v2.2.0`):** `neuro-symbolic-opt`, `@superopt.compile`, `VerifiedSafetensorsLLMEngine`, `verify-ieee754`, and `compile-gpu-mma`.
