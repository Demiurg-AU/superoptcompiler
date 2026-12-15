# OWNER-NATIVE-03 - owner machine procedure (Tiger Lake, WSL2)

Run id: OWNER-NATIVE-03. Branch: integration/cloud-completion. Exact commit: the commit named in the
cloud final report (the first commit that contains this file and the v3 list, or a later one named there).
OWNER-NATIVE-02 (1823105, integration/port02e) is unchanged and is not replaced by this run.

```bash
cd ~/workspace/superoptcompiler
bash scripts/portability/owner_native_03.sh <SHA>          # after `git fetch`, the script is also in the worktree
```
If the script is not yet in your checkout: `git fetch origin integration/cloud-completion && git show <SHA>:scripts/portability/owner_native_03.sh > /tmp/on03.sh && bash /tmp/on03.sh <SHA>`.

What the script does, in order (it stops with exit code 91-99 on a procedure error, before the check):
1. new worktree at exactly <SHA>; stops with HEAD_MISMATCH (95) if HEAD differs;
2. venv with system site packages (numpy, z3-solver, pytest installed only if missing);
3. characterizations of THIS machine, before the check (they write new untracked files only):
   `run expf`, `run silu|swiglu <avx512_generic|avx2_generic|scalar_c>` (C-03, exhaustive 2^31 inputs each),
   `run_wide` (C-12, glibc expf and numpy float32 exp on [-64, 64]);
4. `owner_native_check.py --out-name OWNER-NATIVE-03` against `evidence/portability/CLOUD/ACCEPT/expected-new-test-ids.v3.json`;
5. prints OWNER_CHECK_EXIT=<rc> and REPORT=<path to owner-check.json>, verifies the run's SHA256SUMS,
   archives the run directory AND the characterization data to <Downloads>/OWNER-NATIVE-03.tgz and prints its sha256.

Send back: OWNER_CHECK_EXIT, the REPORT path, the tgz sha256 and the tgz. Look through owner-check.json for private
paths or user names before sharing.

What the gate checks (frozen before the run):
- PREREGISTRATION: 491 new ids vs 8e463b9, 487 PASS + 4 ENV_DEPENDENT (Lean bridge x2, stage04/stage05 LLVM 22 CLI).
  The 13 former FAIL:UNPROVEN_CLAIM tests are now expected PASS: they rely on step 3 (machine-conditional proofs).
- REGRESSION: base tests must not regress; the two F14-b renames (test_installer_cpu_v0182) are registered in v3
  ("renamed") and pass only if the new id has the base status.
- EVIDENCE_INTEGRITY: SHA256SUMS of every earlier stage incl. CLOUD/C-00 ... C-13 and CLOUD/ACCEPT.
- Everything else as in OWNER-NATIVE-02 (KERNEL_EXECUTION with F16 contracts, now also for frontend/*_avx512).

Expected duration: step 3 is the long part (each exhaustive silu/swiglu run enumerates 2^31 inputs).
