# SuperOptCompiler — Translation-Validated & SMT-Backed ML/LLM Compiler

SuperOptCompiler is an experimental optimizing compiler and verification harness for ML/LLM kernels (MLIR/LLVM + Z3 + Alive2 + AVX-512 + CUDA PTX + Rust FFI).

## What Is Actually Implemented & Verified

### 1. Core Translation Validation & Bitvector/FP Verification (Mature)
* **Alive2 LLVM IR Refinement Gate (`verifier/`, `optimizer/`):** Lowers MLIR (`mlir-opt-22` / `mlir-translate-22`) to LLVM IR and checks transformation equivalence (`S ⊒ T`, accounting for `poison`, `undef`, and UB) via `alive-tv`.
* **Z3 SMT Verification & Standalone Checker (`verifier/independent_smt_checker.py`, CLI `verify-smt2`):** Exports SMT-LIB2 scripts with SHA-256 digests and re-verifies them in an isolated process (`cvc5` if installed, or a fresh Z3 subprocess).
* **IEEE-754 Dot-Product Bounds (`verifier/ieee754_ulp_verifier.py`, CLI `verify-ieee754`):** Checks `QF_FP` `fpFMA` finiteness (`NaN`/`Inf`-freedom) and exact rational Higham rounding error bounds ($\gamma_K K B^2$) for `FP32`/`BF16`.
* **Rust E-Graph Engine (`engine/egraph/`):** Rust-based equality saturation core with Python/FFI bindings.
* **Verified AVX-512 / VNNI / CUDA PTX Kernels (`frontend/`, `backend/`):** Code generation for `FP64`, `INT8 VNNI`, `BF16`, `FP8`, `Online Flash-GQA`, `RMSNorm/LayerNorm`, `4D RoPE`, `SwiGLU/GeGLU`, and `mma.sync.aligned.m16n8k16` PTX (validated with `ptxas` when present).

### 2. Experimental / Scaffolded Modules (`v2.3.0` – `v2.4.0`) — Current Limitations
The following modules exist as initial prototypes and **do not yet provide full end-to-end semantic proofs**:
* **Lean 4 Exporter (`verifier/lean4_proof_exporter.py`, CLI `export-lean4`):** Generates standalone `.lean` theorem files and invokes `lean` if installed (`LEAN4_KERNEL_TYPECHECKED_OK`). **Fail-closed:** returns `verdict: "ABSTAIN"` when `lean` is not installed. Current exported theorems prove arithmetic/shape preconditions (e.g. `m > 0`, margin inequalities), not full tensor operational semantics (`lower_correct`). There is no pinned `lean-toolchain` or `lakefile` in this repository yet.
* **CGC / StableHLO Template Exporter (`backend/cgc_mlir_exporter.py`, CLI `export-cgc`):** Emits templated `cgc.partition` (`f16` `matmul + silu`) or `stablehlo.dot_general` (`f32`) MLIR text annotated with the SMT2/Lean certificate SHA-256 and checks concrete dimension alignment in Z3. It does not yet lower arbitrary input graphs or prove semantic equivalence between CGC and StableHLO outputs.
* **DAG Cost Optimizer & Disjoint Buffer Allocator (`optimizer/cse_ilp_extractor.py`):** Uses `Z3 Optimize` to compute DAG selection cost with dependency closure and `Z3 Solver` (`QF_LIA`) to prove non-overlapping byte offsets (`ByteRange`) for two static buffers. It does not yet implement multi-choice e-class extraction or hardware bandwidth/bank contention modeling.

## Quick Verification (Minimal Python Dependencies)
```bash
pip install z3-solver numpy pytest
pytest tests/test_v230_lean4_hydra_mlir.py tests/test_v240_dxcgc_architecture.py -v
```
