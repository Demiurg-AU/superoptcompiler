# FORMAL-02.04-R2 — compositional proof repair

R1 established seven original theorems and isolated a 120-second timeout in
`xor_exec_to_lanes`. Its sole tactic was `rfl`; excessive definitional
reduction is the working hypothesis, not a measured internal cause.

Reuse the exact seven already checked .olean files and their sources, pinned
by the R1 evidence and the reported SHA-256 values. Recheck their imported
axiom reports, all 22 original chunk sources, and the three sealed Sail
records. No emulator rerun or model rebuild.

The only changed original proof is theorem 8. Its statement is unmodified.
Two new helper modules make the argument explicit:

* XorReadBoundary: abstract the destination writer as a function. Evaluate
  three read-only register reads and the raw XOR without reducing a register
  write, using the existing monadic semantics.
* XorExpandBoundary: explicitly unfold the exact VXORPD AST, the packed
  operation, operand shape and read dispatch, stopping at writeLanes.
* StateChunk08: compose the two equalities by congruence and transitivity.

The helpers are checked independently and have their own axiom reports and
bounded processes. The original 15 not-yet-established theorems are then
checked in order; the remaining 14 original proofs are byte-for-byte unchanged.
Every failure stops the sequence and records the first unverified obligation.
The staged proof remains scoped to the pinned Rattle model. Full ISA
adequacy, full VADDPD semantics and arbitrary machine-code refinement remain
unproven. Production HOLD. No changes to main, existing evidence or toolchains.

`python3 -B research/formal-02/02.04/repair.py --commit "$(git rev-parse HEAD)"`
