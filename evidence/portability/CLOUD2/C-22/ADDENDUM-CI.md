# C-22 / ENV-RECHAR-01 CI addendum
CI (ae9a80b) failed 7 negative-control tests on both x86 runners and 2 riscv cross-cell tests on ubuntu-22.04:
- the negative controls assumed a characterization of the running host; CI hosts have another libm. Now a
  fixture `host_chars` uses the real files where they exist and otherwise a MECHANISM FIXTURE (cloud files copied
  to tmp with this host's conditions) that exercises only the refusal/acceptance logic. Checked locally by
  simulating another libm (plugin altering libm_sha256): 22/22 pass; normal run: pass.
- clang 14 (ubuntu-22.04) emits no RVV arithmetic: the cross-cell test now accepts that refusal only for
  clang < 18, the rule test_cloud_cross_platform already uses.
