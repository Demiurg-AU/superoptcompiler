
SuperOptCompiler — Translation-Validated & SMT-Backed ML/LLM Compiler

SuperOptCompiler is an experimental optimizing compiler and verification harness for ML/LLM kernels (MLIR/LLVM + Z3 + Alive2 + Lean 4.36.0 + Rust egg).

Honest Scope & Test Coverage

• CI Coverage: GitHub Actions CI runs a fast self-contained verification subset (12 tests covering Lean 4.36.0 lowering theorems + differential Python↔Lean bridge, Rust egg → Z3 TENSAT ILP, symbolic ∀ m,n,k guards, IEEE-754 dot-product bounds, and non-vacuous shared-memory swizzle checks) out of 485 total tests in the repository. The remaining tests require local LLVM-22 (mlir-opt-22), alive-tv, or specific AVX-512/GPU hardware.
• Lean 4.36.0 Model & Differential Bridge (lean/SuperOpt/TensorLower.lean, optimizer/lean_differential_fuser.py): Proves fuseOps_sound and lower_correct over scalar-abstracted ASTs (HighExpr) and differentially tests the executable Python fuser (py_fuse_ops) against Lean #eval on random ASTs.
• Non-Vacuous Shared-Memory Bank Check (verifier/nonlinear_taylor_ulp.py): Models an 8-row ldmatrix phase in Z3 QF_BV where unswizzled (none) and broken (xor_row_bit0) layouts fail with bank conflicts, while xor_row_bit2 (chunk ^ ((r >> 2) & 1)) proves conflict-freedom. Nonlinear Taylor error bounds return verdict: "ESTIMATE".
• References & Patent Index: See CITATIONS_AND_PATENTS.md for academic origins and related patent literature.

* **$\mathbb{F}_2$ Linear Layouts & Lipschitz Error Composition (`lean/SuperOpt/F2Memory.lean`, `F2SubByteRMW.lean`, `LipschitzErrorComposition.lean`):** Machine-checked $\mathbb{F}_2$ memory layout & sub-byte RMW invariants ported from `superopt-dxcgc`, plus non-tautological compositional error bounds ($L_2 \cdot \varepsilon_1 + \varepsilon_2$) verified via `lake build`.
