# SuperOptCompiler — Formally Verified & Translation-Validated ML/LLM Compiler

SuperOptCompiler combines **Lean 4.36.0** denotational lowering proofs, **Z3 SMT** verification, **Alive2** LLVM IR refinement checks, and a **Rust E-Graph** core to compile and verify ML/LLM tensor kernels.

## Verified Architecture & Guarantees
* **Lean 4.36.0 Lowering Soundness (`lean/SuperOpt/TensorLower.lean`, pinned via `lean-toolchain`):** Machine-checked structural induction proofs of `fuseMatmulSilu_sound` and `lower_correct` (`execLow env (lowerExpr (fuseMatmulSilu e)) [] = some [evalHigh ops env e]`). Fails closed (`ABSTAIN`) if `lean` is absent.
* **TENSAT-Style E-Class ILP Extractor (`optimizer/cse_ilp_extractor.py`):** Exact `Z3 Optimize` extraction enforcing `sum(x_n) == y_C` (one e-node per active e-class), topological acyclicity (`lvl[parent] > lvl[child]`), and Common Subexpression Elimination (CSE).
* **Symbolic Shape Guards & Unified Graph Lowering (`backend/cgc_mlir_exporter.py`):** Proves `forall m, n, k` tile alignment invariants over free symbolic integers in Z3 (`QF_LIA`) and lowers identical `TensorGraphIR` semantics (`dtype` + op sequence) into either Microsoft `cgc.partition` or OpenXLA `StableHLO`.
* **Alive2, IEEE-754 ULP & Native Kernels:** LLVM IR translation validation (`alive-tv`), `QF_FP` dot-product finiteness + Higham bounds (`verify-ieee754`), and verified AVX-512 / VNNI / CUDA Tensor Core PTX generators.
