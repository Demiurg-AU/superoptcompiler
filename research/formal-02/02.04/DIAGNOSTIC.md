# FORMAL-02.04-R1: bounded state-proof isolation

The sealed 02.04 run timed out during the monolithic Rattle proof (exit 124).
No theorem is assumed false or proved on the basis of that code. Reuse the
three successful concrete Sail probes; recheck their evidence records, exact
bodies, vector state and instruction/return trace without executing Sail again.

The diagnostic reads the original Lean log, checks exact source identity,
and partitions the original declarations in order into 22 modules, one
theorem per module with any preceding definitions. The statements and proof
texts are kept byte-for-byte, with only imports and the heartbeat limit
changed. The import chain includes the pinned, already-proved decoder.
Each module has a 120-second external limit, 1,000,000 heartbeats, and a
20-minute aggregate scheduling budget (excluding preparation, per-process
termination grace and final audit). Stop at the first unverified theorem,
record its full log, and preserve the preceding results in a new WSL evidence
directory. This isolates the first blocked declaration under the segmented
configuration, not necessarily the exact point of the old monolithic timeout.

If all 22 succeed, audit all transitive axioms in a final import module.
Only then may the scoped XOR state task PASS. No global LLVM/ISA refinement
claim; production stays HOLD. No existing evidence, main, model sources,
toolchain binaries or existing model builds are changed.

`python3 -B research/formal-02/02.04/diagnose.py --commit "$(git rev-parse HEAD)"`
