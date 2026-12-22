# FORMAL-02.04-R9

R8 verified 18/22 original state theorems and all seven helper obligations.
The next theorem dispatch_if_enter reached its 180-second wall-clock
limit with an empty log. This is not a counterexample; the exact slow
reduction inside the proof is not established by that log.

Use two separate small modules: one proves generic sequencing after a
successful or faulting guard with both computations abstract; the other
unfolds only the exact decoded instruction's execution unit and dispatch.
Compose these proofs with the already verified xor_exec theorem.
Apply the fault specialization to the last two original statements without
unfolding the XOR body during exception reasoning.

Reuse 18 original and seven helper artifacts. The four newly introduced
helper statements must pass Lean and the axiom audit before proceeding.
Original theorem statements, Rattle and Sail sources and main stay
unchanged. No rebuild or emulator replay. Production HOLD.
