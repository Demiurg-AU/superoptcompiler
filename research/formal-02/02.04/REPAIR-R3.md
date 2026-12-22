# FORMAL-02.04-R3 — vector write boundary

R2 established 8 of 22 original theorems and two helper proofs. The ninth
theorem, zero_lanes_to_write, timed out after 120 seconds with an empty log.
Expensive definitional reduction is a hypothesis; the internal cause has not
been instrumented. Keep all sealed R1/R2 artifacts and reuse their OLEAN files.

- Check all historical bindings, the eight original proof hashes and both
  helper hashes. Recheck imported axiom reports, and the historical Sail
  results (three cases, seven oracle controls).
- Factor the lane merge into a read-only computation with an abstract writer.
  Apply the existing clear_two_lanes equality before invoking that writer.
- Proactively factor the next vector write and compose the resulting equality
  with the earlier XOR proof, instead of asking the elaborator to reduce the
  entire machine state. Only original proof bodies 9, 10 and 11 change.
- Check the remaining original theorems in order; run an aggregate axiom audit
  only if all 22 original and 7 helper obligations pass. Stop on the first
  failed module, preserving all new evidence. No unproved assumptions added.

All new Lean code is a candidate until checked with the pinned WSL toolchain.
No model rebuild, native kernel run, main change or production promotion.
Even a successful result is restricted to the pinned Rattle XOR state model;
Sail is a concrete witness, not a universal proof of VADDPD.

Run from the existing research checkout:

    python3 -B research/formal-02/02.04/repair_r3.py --commit "$(git rev-parse HEAD)"

