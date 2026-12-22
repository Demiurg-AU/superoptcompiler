# FORMAL-02.04 — independent state semantics

Reuse the pinned Rattle and Sail builds and exact ELF artifacts from 02.02/02.03.
No changes to production, main, system toolchain, upstream sources, or previous evidence.
All run-specific artifacts and sealed manifests remain in WSL.

* Rattle: 22 Lean obligations directly about its upstream bit-vector, SIMD, register
  and dispatch functions. Bind the real decoded VXORPD AST to the transition,
  prove zero-computation, low-bank zeroing, both XCR0.zmmHi256 cases, other
  register preservation, and two fault guards. No reimplementation of the
  instruction semantics. No full fetch, CET, paging or trap-cycle claim.
* Sail: three concrete probes, exact corrected and defective bodies and a labelled
  synthetic XOR + NOP + RET control. Start with nonzero YMM0 and sentinel YMM1,
  compare vector bytes, RDI, RSP, RFLAGS and MXCSR, plus instruction/return trace.
  Seven oracle controls reject corrupted records.
* Strictly bind transitive Rattle imports and unchanged model/toolchain hashes.
  No model rebuild; only the new local Lean module and isolated probe wrappers.
* A PASS is scoped to the XOR state theorem and concrete Sail probes. It is not
  independent proof of VADDPD, full model adequacy or general backend refinement.
  On any failed obligation report ABSTAIN and keep production HOLD. Next stage
  02.05 addresses memory/FP64 in the independent model.

Run from the existing research/formal-02 checkout with
`python3 -B research/formal-02/02.04/state.py --commit "$(git rev-parse HEAD)"`.
