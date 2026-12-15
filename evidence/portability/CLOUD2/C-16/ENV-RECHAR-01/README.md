# ENV-RECHAR-01 — recharacterization after the glibc update (owner decision: option b, 2026-12-15 14:56 CET)

Resolves ENV-INCIDENT-01 (C-17) without changing the system: no glibc downgrade, no apt-mark hold, no isolated
old-environment container (not needed; the old files are kept and remain valid for the old environment only).

| | old | new |
|---|---|---|
| conditions key | 27bb648d33e12c71 | 215130c480d9ad22 |
| glibc packages | 2.39-0ubuntu8.12 | 2.39-0ubuntu8.13 |
| libm.so.6 sha256 | 5dcc4d25466e29ca… | 9f251faba7797b5f… |
| glibc version string, cpu_fma, numpy 2.5.3 | equal | equal |

Details: environments.json. Cause and why incompatible: the characterizations measure one libm binary; its bytes changed.

## What was done
- Old 12 files: unchanged (old-characterizations.sha256 re-verified after the runs: OK).
- New 12 files, same scripts, unmodified (run.py expf/silu/swiglu x 3 profiles, run_wide.py, run_rigorous.py):
  new-characterizations.sha256. CPU ≈ 45 min wall in two parallel lanes.
  Disclosure: the single-thread run_rigorous main was stopped on purpose (exit 143) after it had written
  expf_rel_rig and expf_rel_wide_rig; np_expf32_rel_wide_rig was then produced by the script's own parallel mode
  (`run_rigorous numpy`, 8 min), the same path C-16 used.
- verification.json:
  - full range: every file's input count equals the count derived independently from float32 bit patterns;
    conditions of every file equal this host's.
  - reference: worst points of the rigorous kinds recomputed at 60 digits (mpmath) for glibc expf (per part) and
    numpy exp: reported >= true everywhere (conservative).
  - rig vs expl: |rho_rig - rho_expl| = 5.2e-16 <= 2^-40.
  - result: every measured maximum is bit-identical to the old environment's (an outcome of the re-measurement,
    not an assumption). Softmax rigorous bounds n=2/18/130: 7.7485e-07 / 1.7285e-06 / 8.4044e-06.
- C-21 integration: the ranged engine's run (made at 13:58, already in the new environment) equals the new
  np_expf32_rel_wide_rig in count, maximum and argmax.
- The 9 tests registered as ENVIRONMENT in C-17 re-run with unchanged files and criteria: 9 passed
  (environment-tests-rerun-junit.xml; full suite C-22 run: 9 FIX, all registered).

## Negative controls from the real update (tests/test_cloud2_cert_cache.py, C-15)
- old certificate (old libm conditions + old characterization file digests, correctly re-signed) in the new
  environment -> CERTIFICATE_STALE (math_library, characterization_files)
- new certificate in its environment -> accepted only through verify() (call observed), then run_certified works
- damaged characterization (truncated, negative max, NaN max, no conditions) -> load() None -> PROVEN refused.
  Code change: numeric_characterization._read_valid (before: a truncated file raised, a NaN/negative maximum was used)
- missing characterization -> PROVEN refused
- incompatible certificate never applied automatically: a rebuild into the same directory produces a fresh VALID
  certificate; only certificate.py reads cert.json
- mutation checks N1-N3: 3/3 caught
These tests were added after the C-15 preregistration, at the owner's request of 14:56 (not preregistered).
