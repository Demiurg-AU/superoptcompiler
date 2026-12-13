# Academic Sources & Technical Patent References

> **Disclaimer:** This document tracks academic algorithms and publicly available patent literature relevant to the techniques implemented in `SuperOptCompiler`. It is a technical engineering index, not a legal Freedom-to-Operate (FTO) opinion.

## 1. Academic & Industry References

| Module / Component | Primary Reference | License / Origin | What Was Implemented / Adapted |
| :--- | :--- | :--- | :--- |
| `engine/egraph/` | Willsey et al., *egg: Fast and Extensible Equality Saturation*, POPL 2021 | MIT / Apache-2.0 (`egg = "0.11.0"`) | Scalar/MBA equality saturation runner with `--dump-egraph-json` export. |
| `optimizer/cse_ilp_extractor.py` | Yang et al., *Equality Saturation for Tensor Graph Superoptimization (TENSAT)*, MLSys 2021 | Academic paper | Z3 `Optimize` ILP extraction with `exactly-one` per e-class, topological acyclicity, and CSE. |
| `verifier/alive_gate.py`, `optimizer/neuro_symbolic_loop.py` | Lopes et al., *Alive2: Bounded Translation Validation for LLVM*, PLDI 2021 | MIT (`alive-tv`) | LLVM IR refinement validation (`poison`, `undef`, UB) when `alive-tv` is installed. |
| `verifier/ieee754_ulp_verifier.py` | Higham, *Accuracy and Stability of Numerical Algorithms*, SIAM | Numerical analysis standard | Exact rational Higham dot-product error bounds ($\gamma_K K B^2$) and `QF_FP` finiteness checks. |
| `verifier/nonlinear_taylor_ulp.py` | Solovyev et al., *Rigorous Estimation of Floating-Point Round-Off Errors with Symbolic Taylor Expansions (FPTaylor)*, TOPLAS 2018 | Academic reference | First-order Lipschitz error propagation formula (`verdict: "ESTIMATE"`, not formally proved). |
| `backend/cgc_mlir_exporter.py` | Microsoft DirectX *Compute Graph Compiler (DXCGC)* & *OpenXLA StableHLO* | Public specifications | Symbolic Z3 `forall m,n,k` tile guards and template IR lowering for `cgc.partition` / `StableHLO`. |
| `lean/SuperOpt/TensorLower.lean` | Moura & Ullrich, *The Lean 4 Theorem Prover and Programming Language*, CADE 2021 | Apache-2.0 (`Lean 4.36.0`) | Denotational semantics of `HighExpr`, `fuseOps_sound`, `lower_correct`, and differential `#eval` bridge. |

| `lean/SuperOpt/F2Memory.lean`, `F2SubByteRMW.lean` | Zhou et al., *Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using F2*, ASPLOS 2026 | Academic reference | Formal $\mathbb{F}_2$ layout rank & sub-byte read-modify-write conflict lemmas. |
| `optimizer/rule_generalizer.py` | Mukherjee & Regehr, *Hydra: Generalizing Peephole Optimizations with Program Synthesis*, OOPSLA 2024 | Academic reference | Precondition-guarded rewrite template prototype (`C1 == C2`). |
| `verifier/`, `optimizer/cse_ilp_extractor.py` | de Moura & Bjørner, *Z3: An Efficient SMT Solver*, TACAS 2008 | MIT (`z3-solver`) | `QF_LIA`, `QF_BV`, `QF_FP`, and `Optimize` ILP backend. |
| `optimizer/cse_ilp_extractor.py` | *EquiForge* (`arXiv:2609.12330`) & *SmoothE* (ASPLOS 2025) | Related work (not implemented) | Referenced as future direction for empirical hardware cost calibration. |

## 2. Related Patent Literature (Technical Reference Only)

| Patent Number | Assignee | Technical Area | Relevant Features in Codebase |
| :--- | :--- | :--- | :--- |
| `US 12,141,082` | NVIDIA Corporation | Tensor Memory Accelerator (TMA) swizzle modes (`SWIZZLE_128B`, etc.) for shared memory layouts | Shared-memory XOR-swizzle bank-conflict modeling in `verifier/nonlinear_taylor_ulp.py` and PTX generators. |
| `US 12,693,857` | NVIDIA Corporation | Warp-group matrix multiplication and shared-memory bank layout scheduling | `mma.sync.aligned.m16n8k16` PTX tiling and shared-memory layout alignment. |
