# OWNER-NATIVE-02 - commands for the owner machine (Tiger Lake, WSL2)

Run on the integration branch at the exact ACCEPT commit (replace <SHA> with the commit named in the reply).
Nothing is merged; main is not touched; the run writes a NEW directory and never overwrites one.

```bash
cd ~/workspace/superoptcompiler
git fetch origin integration/port02e
git worktree add ~/workspace/superopt-native-02 <SHA>
cd ~/workspace/superopt-native-02
test "$(git rev-parse HEAD)" = "<SHA>" && echo HEAD_OK
python3 scripts/portability/owner_native_check.py \
  --env-label "NATIVE owner Tiger Lake, WSL2" --out-name OWNER-NATIVE-02
RUN=$(ls -d evidence/portability/OWNER-NATIVE-02/RUN-* | tail -1)
(cd "$RUN" && sha256sum -c --quiet SHA256SUMS && echo RUN_SUMS_OK)
tar -C evidence/portability/OWNER-NATIVE-02 -czf /mnt/c/Users/Admin/Downloads/OWNER-NATIVE-02.tgz "$(basename "$RUN")"
sha256sum /mnt/c/Users/Admin/Downloads/OWNER-NATIVE-02.tgz
```

EVID-01 (still open): please also archive the three earlier runs unchanged:

```bash
cd ~/workspace/superopt-native.jYtio9Ut/evidence/portability
tar -czf /mnt/c/Users/Admin/Downloads/OWNER-NATIVE-01-and-02e-runs.tgz \
  PORT-01-native-owner/RUN-20261214T170846Z-11587 \
  PORT-02e-native-owner/RUN-20261214T184449Z-72574 \
  PORT-02e-recheck/RUN-20261214T191150Z-101892
sha256sum /mnt/c/Users/Admin/Downloads/OWNER-NATIVE-01-and-02e-runs.tgz
```
(The Windows user folder may differ from `Admin`.) Before sharing, look through owner-check.json for anything private
(paths, user names); the runs contain no keys by design.

What the gate checks in OWNER-NATIVE-02 (frozen before the run):
- PREREGISTRATION against `evidence/portability/INT-port02e/ACCEPT/expected-new-test-ids.v2.json`: 306 new tests vs 8e463b9 with their
  expected status - 289 PASS, 13 FAIL:UNPROVEN_CLAIM (S07-F03/F04), 4 ENV_DEPENDENT.
- KERNEL_EXECUTION uses the F16 expectation where a generator contract exists, otherwise the factual I witness.
- NUMERICAL_EMPIRICAL uses the F11 rule (M=PASS only at registered numeric assertions); F13 ABSTAIN counts as NOT_TESTED.
- ISA levels (F10) per T5 test with one causal instance per class.
