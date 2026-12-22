# FORMAL-02.05.04 — binary64 raw value bridge

Prerequisite: the R4 run of 02.05.03, pinned result and proof artifacts.
The runner reuses both prepared model toolchains and recompiles only
the two new proof modules after replaying 78 prior axiom reports.

- RawWordRoute (9 reports): exact bit write, packed sign and magnitude,
  field bounds, reconstruction and quiet-NaN raw representation.
- RawLaneBridge (9 reports): mutually exhaustive normal, subnormal,
  both signed zeros, infinities and NaNs; a universally quantified
  lane value theorem and its four-lane tuple corollary.

The scope is the independent model's binary64 value operation +0 + x
with Mxcsr.initial. The shared raw function has already been bound to
the separate local model by LocalFP64. The four-lane theorem concerns
values only, not a vector register update, exception flags, virtual
memory access, arbitrary rounding modes or all machine instructions.
Production stays HOLD. No compiler/model rebuild or native execution.

A successful compilation with the exact report sets and permitted
transitive axioms is required for PASS. Otherwise preserve ABSTAIN and
the first blocked module log in a separate WSL evidence directory.
