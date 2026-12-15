# ENV-INCIDENT-01 — glibc upgraded as a side effect of the LLVM 22 install

- When: 2026-12-15 13:26 UTC (raw/dpkg-upgrade-log.txt), during exploratory C-18 work, before the C-17 full-suite run.
- What: `apt install` of LLVM 22 from apt.llvm.org also upgraded libc6, libc-bin, libc6-dev, libc-dev-bin, libc6-i386
  from 2.39-0ubuntu8.12 to 2.39-0ubuntu8.13. libm.so.6 sha256 is now 9f251fab… (was 5dcc4d25…).
- Effect: the machine-conditions key changed 27bb648d33e12c71 -> 215130c480d9ad22. Every machine-conditional
  characterization (expf/silu/swiglu, *_rig) no longer applies on this machine. Derivations that need them refuse;
  9 tests that expected PROVEN now fail. This is the designed fail-closed behaviour, not a code defect.
- Not done: a downgrade back to 8.12 (debs prepared) was refused by the session's automatic safety check.
  It needs explicit owner approval. No workaround was attempted.
- Recorded in: raw/glibc-now.txt, raw/first-run-diff.json, raw/allow.json (the 9 regressions are registered as
  ENVIRONMENT, not FIX).
- Historical evidence for C-00…C-16 is unchanged; it was produced under 8.12.
- Resolution options: (a) owner approves the downgrade and the C-17 suite is re-run under 8.12;
  (b) characterizations are regenerated for key 215130c480d9ad22 (~45 min CPU, free) and stored alongside the old ones.
  Until one of them is done, the 9 regressions stay open.
