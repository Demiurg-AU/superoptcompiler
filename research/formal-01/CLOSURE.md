# SUPEROPT-FORMAL-01 — scoped research closure

Status: COMPLETE (scoped model research cycle).
Production: HOLD. No compiler, toolchain, workflow, architecture or main-branch change.

## Scope

The final audit at research commit
`7977911852e7a610f70af4869d3bcc9605f9be90`
was reported successful by the local operator. The authoritative execution
witnesses, manifests, binaries and proof objects remain in the local WSL
workspace; this note is a research status record, not a replacement for them.

The claim is restricted to the exact `pick` function and the admitted
LLVM IR, memory, FP64/MXCSR, x86 instruction, decoder, RET and ABI models.
The positive result is directional refinement within that model, including
a nonempty input domain and the explicit return/ABI postcondition. The
defective displacement has a model counterexample. Agreement on the four
selected FP64 words is sufficient and strictly weaker than agreement over
all twelve words; safety/definedness and native entry requirements remain.
This weakens the agreement contract, not the actual source load or measured
runtime.

## Final local report

- Verdict: PASS_FINAL_SCOPED_FORMAL_AUDIT.
- 14/14 pinned proof modules freshly compiled, 254/254 axiom reports checked,
  five final claims rebound.
- 14/14 rebuilt proof objects byte-identical to the historical objects; no
  historical proof objects copied into the fresh replay build.
- Exact IR binding and 4/4 ELF body re-extractions; two executable-segment
  bindings verified.
- 17/17 historical AVX-08 evidence manifests reverified. Earlier numerical
  and independent LLVM rebuild witnesses were reused, not rerun by 01.11.
- Final manifest verification reported PASS.

The replay uses the same pinned Lean installation and the same model.
It is an independent fresh reconstruction, not validation by a different
proof assistant or an independent full ISA semantics.

## Residual research register (separate from the completed cycle)

| ID | Open obligation | Bounded completion criterion |
| --- | --- | --- |
| FORMAL-02 | Independent ISA/model correspondence for the exact body | Pin an independently sourced executable semantics for the admitted instruction forms and prove/validate its correspondence to the existing model, including relevant memory, floating-point, return and ABI effects. Explicitly record any unsupported cases and trust assumptions. |
| FORMAL-03 | Native Alive2 validation of the exact IR pair | Bind exact inputs and validator/solver versions. Require successful native positive refinement and negative controls; timeout or unsupported semantics remains ABSTAIN. Alternative proofs are separate witnesses. |
| FORMAL-04 | LLVM IR semantic coverage | Specify a bounded supported IR subset and prove correspondence with an authoritative semantics for that subset, including poison/undef, definedness and memory. Expand coverage incrementally, not by assuming full LLVM. |
| FORMAL-05 | Translation validation of generated machine code | Extend exact-byte decoding, semantic correspondence and scoped refinement to selected real SUPEROPT kernels; unsupported paths remain unproved. |

Full LLVM semantics formalization, full machine-code refinement and native
Alive2 full success are NOT_PROVEN / incomplete. Global absence of LLVM
defects is NOT_PROVEN and is not a finite completion criterion for this
research cycle. Any universal correctness theorem must explicitly specify
its model, domain and assumptions.

Suggested next research priority: FORMAL-02.01, inventory and exact-rule
coverage of independent x86 semantic models against the already pinned
three instruction forms. Do not start a new blocking gate or change the
production program on the strength of this note.
