# FORMAL-02.03 — exact byte decoding

Run in the existing research/formal-02 checkout:
`python3 -B research/formal-02/02.03/decode.py --commit "$(git rev-parse HEAD)"`.

Uses exactly the sealed 02.02 preparation and the four ELF artifacts from
FORMAL-01.01; verifies the pinned hashes, source revisions, current checkpoint,
and existing ELF symbol/segment/relocation bindings. No Rattle/Sail rebuild,
new model download, global toolchain change, or native execution of pick.

Rattle: build only a new proof file using existing Lean 4.33.1 and X86.olean.
The exact byte constants come from the extracted symbols. Nine obligations
include four exact model AST decodes, two exact partitions, distinct offsets,
truncated-input and no-AVX rejection. The decoder's input dialect is explicit.
Kernel proofs, a clean exit and permitted axiom reports are required; a timeout
or failed theorem is ABSTAIN. All imported model olean files are hashed at
entry and exit (not independently historically attested).

Sail: link minimal fresh static ELF test wrappers containing the exact bytes
and independently re-extract each linked pick symbol. Execute only through
the existing Sail user-mode emulator, capture binary outputs and RIP/RSP
trace. Fixed and defective must produce 7..10 and 5..8 respectively, and trace
0,4,9 plus the return site. UD2 and disabled-AVX controls require #UD.
These are concrete executable-model witnesses, not a proof of Sail's AST
or universal correctness. No claim of independent vendor validation, full
LLVM semantics, or arbitrary machine code equivalence. Production stays HOLD.

Evidence is sealed in ~/workspace/SUPEROPT-FORMAL-02-03.*. No historical
evidence mutation, no uploads. The runner leaves 02.02 current.json intact.
A local failure does not alter main or trigger another build.
