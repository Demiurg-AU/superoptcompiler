# CI-FIX-01 — Python 3.10 regression introduced by C-14, found late

- Found: 2026-12-15, while checking CI for the v2 branch (should have been checked after each stage; it was not).
- Symptom: Portability workflow red on x86_64 since 46e7cb7 (C-14).
  - ubuntu-22.04 (Python 3.10): 59 failures, 57 of them `AttributeError: module 'hashlib' has no attribute 'file_digest'`
    in runtime/verified_library.load_verified, which C-14 put on the main execution path (load by digest).
  - ubuntu-24.04: 1 failure, test_int_accept frozen-list guard — the known-red registered in C-14 (resolved only by
    freezing OWNER-NATIVE-04 on v2; unchanged).
  - arm64: green.
- Local runs (Python 3.13) could not show it. ci-failed-log.txt is the failed-job log of run for c664253.
- Fix: `_sha256_stream` falls back to chunked hashlib.sha256 when file_digest is absent. Same digest, same refusal.
- Tests: tests/test_cloud2_py310_compat.py (2 tests, monkeypatch removes file_digest). Mutant "always call
  file_digest" -> 2 failed (caught).
- Consequence for C-14…C-18 CI claims: their x86_64 ubuntu-22.04 CI was red; the gate results did not claim CI
  green, but CI was not reported. Status of "CI for C-14…C-18": FAILED (22.04) -> to be re-checked on this commit.
- Not changed: scripts/accept_v0182.py, scripts/normalize_legacy_archive.py also call file_digest; they are not run
  by CI. Left as is (recorded).
