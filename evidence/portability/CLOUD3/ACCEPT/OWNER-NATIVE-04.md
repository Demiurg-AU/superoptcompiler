# OWNER-NATIVE-04 - owner machine procedure (Tiger Lake, WSL2)

Run id: OWNER-NATIVE-04. Branch: integration/cloud-completion-v3. Exact commit: the commit named in the
Phase III final report (the first commit that contains this file and the v4 list, or a later one named there).
OWNER-NATIVE-01/02/03, their scripts, frozen lists (v1/v2/v3), criteria and evidence are unchanged and are not
replaced by this run. The v3 list stays bound to its checkpoint fca57ee (checked there, in a worktree).

```bash
cd ~/workspace/superoptcompiler
git fetch origin integration/cloud-completion-v3
git show <SHA>:scripts/portability/owner_native_04.sh > /tmp/on04.sh && bash /tmp/on04.sh <SHA>
```

What the script does, in order (exit code 91-99 = procedure error before the check):
1. new worktree at exactly <SHA>; HEAD_MISMATCH (95) if HEAD differs; venv with system site packages
   (numpy, z3-solver, pytest, mpmath, cvc5, ml_dtypes installed only if missing);
2. Step A (C-24-A/B): measures THIS machine's manifest with the repository generator
   (`DISTRIBUTION-2.5.0.owner.json`, compared tool by tool with the 2.4.0 pins in `tools-vs-2.4.0.json`) and
   exports `SUPEROPT_DISTRIBUTION_MANIFEST` for this installation only (tests that build their own manifest
   scenarios are not affected);
3. Step A2 (C-25/C-26): builds the external proof checker ethos at the commit cvc5 1.5.0 pins (needs git, cmake,
   ninja, a C++ compiler; GMP headers extracted from the libgmp-dev .deb) and provides llvm-mc-22/llvm-objdump-22
   (your LLVM 22 if installed, otherwise extracted from apt.llvm.org packages, not installed). Without them the
   dependent tests FAIL - they are not skipped and not hidden;
4. Step B (C-23/C-21): characterizations of THIS machine - resumable (re-run the script after an interruption;
   finished kinds and valid receipts are skipped), reproduced with host-local receipts, coverage-checked against
   the full domain, archived (never the host key);
5. `owner_native_check.py --out-name OWNER-NATIVE-04 --frozen evidence/portability/CLOUD3/ACCEPT/expected-new-test-ids.v4.json`
   (also verifies SHA256SUMS of CLOUD2/* and CLOUD3/* evidence);
6. prints OWNER_CHECK_EXIT and REPORT, verifies the run's SHA256SUMS, writes <Downloads>/OWNER-NATIVE-04.tgz
   (run directory + PRE directory with manifest, prerequisites and characterizations) and prints its sha256.

Send back: OWNER_CHECK_EXIT, REPORT path, tgz sha256 and the tgz. Look through owner-check.json for private paths
or user names before sharing.

What the gate checks (frozen before the run, unchanged gate code):
- PREREGISTRATION: 761 new ids vs 8e463b9 - 757 PASS + 4 ENV_DEPENDENT (the same 4 as v3: Lean bridge x2,
  stage04 native probe, stage05 toolchain-status CLI). Cloud evidence: 3 of the 4 pass here with Lean 4.36 and
  LLVM 22; stage04 additionally needs alive2.
- REGRESSION: base tests must not regress; the two registered renames of v3 are kept.
- EVIDENCE_INTEGRITY, KERNEL_EXECUTION and the rest as in OWNER-NATIVE-03.

Known causes from OWNER-NATIVE-02 that Phase III addresses (expected effect, NOT_TESTED on your machine):
DISTRIBUTION_VERSION_MISMATCH (C-24-A selector + C-24-B fields + Step A manifest). The 2 cause mismatches,
10 SAFE_REFUSAL and 2 TypeError need your new logs to be classified.
