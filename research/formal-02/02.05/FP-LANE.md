# FORMAL-02.05.03 — exact FP64 rounding and class route

Inputs and prior proof hashes come from the validated 02.05.02 run.
Both model builds are reused. The identical SharedFP64 definitions
describe the old raw-word contract; LocalFP64 checks that binding.

The Rattle proofs target its actual Ieee and FloatOp functions under
Mxcsr.initial. ExactRoundRoute establishes the intermediate exact
rational result, logarithm/exponent shift, exact division and encoded
magnitude for normal and subnormal numbers. FPLaneRoute connects the
actual lane function and input fields to the finite, infinity and NaN
branches of the independent model. Zero magnitude includes the signed
zero rule under round-to-nearest.

The final raw output is still expressed via the independent Ieee.pack
and Ieee.quiet functions: their bit-level correspondence with SharedFP64
is the next step. This stage does not prove a joint vector transition,
exception-flag equivalence, arbitrary MXCSR controls, or full ISA
refinement. No production changes or native-kernel execution are made.

All 22 new obligations must compile with the allowed axiom set under
the pinned Lean versions. The runner checks 56 earlier reports; it
seals separate evidence and returns ABSTAIN on any unresolved proof.
