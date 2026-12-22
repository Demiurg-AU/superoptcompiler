# FORMAL-02.05.02 — conditional resolved-byte read relation

The shared source describes little-endian assembly of four adjacent
64-bit words from 32 resolved bytes. It is built separately under the
two already pinned Lean versions. The local proof binds the old
MemoryContract read to this source at offset 48 under its source
precondition. The independent Rattle proof binds Contents.read,
Bits.ofBytes and Bits.lane to the same shared mathematical definitions,
conditional on equality of the ordered input bytes.

This is not a proof of address translation, successful virtual memory
access, fault behavior, the whole VADDPD transition, or LLVM-to-machine
refinement. No model or compiler is rebuilt. The earlier Sail results
are historical concrete witnesses, not new universal proofs.

Run memory.py in the pinned research checkout. The runner verifies the
prior manifests, exact upstream source bindings, both toolchains,
prior proofs and the import tree. It requires all 13 new theorem axiom
reports and successful Lean exits. Failure produces ABSTAIN and
preserves the diagnostic evidence. Production remains HOLD.
