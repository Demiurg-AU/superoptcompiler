# FORMAL-02.04-R5

R4 passed original theorem 9 and both lane helpers. It failed the aggregate
VecWriteBoundary module on vec_zero_boundary and vec_set_zero_run. The
first theorem in that failed module printed an acceptable axiom report,
but it is not counted because the module exited unsuccessfully.

R5 preserves the old helper source for provenance and uses a separate
candidate file, copied into the new evidence directory under the same Lean
module name. It separates the closed zero-splice computation from state
monad reduction and proves the setVec/xorPost equality pointwise.
The three helper statements and every original theorem statement stay
unchanged. The existing pinned state model, runner budgets, axiom policy
and Sail evidence remain unchanged.

Reuse 9 original and 4 helper OLEAN artifacts from the sealed R1–R4
chain, with a fresh import axiom audit and exact hash checks. Resume at
VecWriteBoundary. Do not count results from modules with errors or a
sorryAx dependency. Production HOLD pending all checks.
