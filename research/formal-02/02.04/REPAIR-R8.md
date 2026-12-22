# FORMAL-02.04-R8

R7 confirmed 17/22 original theorems and all seven helper obligations.
The next failure, in StateChunk18, has a parser error at the multiline
nested structure update in readyState, followed by a failed guard rfl.
Do not infer a semantic counterexample from this invalid declaration.

Use explicitly typed Cr4, Cr0 and Xcr0 record updates on the actual
SystemRegs parent, preserving all other state fields. Apply the same
construction style to disabledState and tsState. No original theorem
statement changes. Retain the guard/refinement and fault proof goals;
Lean must check them over the corrected definitions.

Reuse 17 original and seven helper artifacts after integrity, exact-source,
import-tree and axiom audits. Continue at theorem 18 with the R7 dispatch
proof retained. No emulator replay, model rebuild, main change or new
trusted axiom. Count only successful Lean modules and require the aggregate
axiom replay. Production HOLD. Full VADDPD and ISA refinement remain open.
