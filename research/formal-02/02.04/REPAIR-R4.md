# FORMAL-02.04-R4

The R3 run completed integrity verification and reused 8 original proofs and
2 helper proofs. It stopped before theorem 9: Lean resolved the literal
`0#128` as `BitVec 128` and could not resolve dot notation `lane`.
The accompanying rfl error has not been independently diagnosed.

R4 calls the pinned upstream function `Bits.lane` explicitly. It also checks
the concrete two-lane list separately by kernel decision, so the state
normalization does not have to reduce the lane extraction and merge at the
same time. No theorem statements change. All remaining proof obligations
continue through the existing R3 runner, with the original timeout/axiom
requirements and unchanged model and toolchain. R3 evidence is independently
bound before retrying. No new proof accepted until Lean returns success and
the aggregate axiom audit passes. Production HOLD.
