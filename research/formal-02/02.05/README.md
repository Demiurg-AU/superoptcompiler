# FORMAL-02.05.01 — scoped address, operand and FP64 entry lemmas

Reuse the successful 02.04-R9 proof chain and 02.02 model installations.
Verify exact prior result, original theorem statements, proof artifacts,
decoder, four ELF bindings and upstream source blobs. No model or compiler
rebuild, emulator replay, native execution, or system configuration change.

Ten obligations in three bounded Lean modules bind the actual pinned Rattle
definitions for the effective 64-bit offset, unmasked packed operand shape,
memory-load route, instruction body, MXCSR and scalar add entry. The final
arithmetic lemma concerns the exact intermediate positive finite sum only.

Conditional on PASS, 02.05.02 will handle the memory-read relation; 02.05.03
will handle binary64 rounding, signed zero, NaN and exceptions; 02.05.04
will combine the state transitions. No claim is made here about complete
paging, fault behavior, floating-point, instruction, ISA or LLVM adequacy.
A timeout or nonzero verifier exit remains ABSTAIN. All evidence is local.
Production HOLD; no changes to main.
