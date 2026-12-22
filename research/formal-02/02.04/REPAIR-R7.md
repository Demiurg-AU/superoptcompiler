# FORMAL-02.04-R7

R6 verified 15/22 original theorems and all seven helper obligations. The
first failure is theorem 16 (xor_other_vector). Lean leaves an implication
whose premise contradicts the supplied nonzero register hypothesis; the
previous simp call did not use that hypothesis. Discharge the implication
by explicit contradiction. Keep the original theorem statement.

For theorem 19, proactively isolate the continuation of the SIMD guard
in a fixed-result function and apply congrArg to the existing guard
hypothesis, rather than rewriting the full dispatch expression. The
statement and the upstream instruction semantics are unchanged. This
uses the pinned Instr.dispatch and Sem.run definitions.

Reuse 15 original and seven helper artifacts after integrity, exact-source,
import-tree and axiom audits. Continue at theorem 16. No emulator replay,
model rebuild, main change, or new trusted axiom. Count only successful
Lean modules. Production HOLD. Full VADDPD and ISA refinement remain open.
