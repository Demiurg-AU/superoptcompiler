"""INT F11/F10/F16 fixtures (not collected by `pytest tests`; run by the witness harness).
k_vadd: AVX2 vector add (vector computation + vector store).
k_scalar_vcopy: scalar adds into a buffer, then an AVX vector copy to the output (vector STORE of a
scalar-computed result - must not count as ISA_COMPUTATION).
libwf_causal_scalarclaimed.so: the same vector add, but its generator contract says SCALAR_ONLY (F16 control).
NOT evidence of production-kernel execution."""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

SRC = r"""
#include <immintrin.h>
void k_vadd(const int *a, const int *b, int *c, int n){
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_si256((__m256i*)(c+i), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(a+i)),
                                                          _mm256_loadu_si256((const __m256i*)(b+i))));
  for (; i < n; i++) c[i] = a[i] + b[i];
}
void k_scalar_vcopy(const int *a, const int *b, int *c, int n){
  int tmp[256];
  for (int i = 0; i < n && i < 256; i++) tmp[i] = a[i] + b[i];          /* scalar: -fno-tree-vectorize */
  int i = 0;
  for (; i + 8 <= n && i + 8 <= 256; i += 8)
    _mm256_storeu_si256((__m256i*)(c+i), _mm256_loadu_si256((const __m256i*)(tmp+i)));
  for (; i < n && i < 256; i++) c[i] = tmp[i];
}
"""
_D = Path(os.environ.get("WF_BUILD_DIR", "/tmp/superopt-wf"))


def _build(name, flags):
    _D.mkdir(parents=True, exist_ok=True)
    so = _D / f"lib{name}.so"
    if not so.exists():
        (_D / f"{name}.c").write_text(SRC)
        subprocess.run(["gcc", *flags, "-shared", "-fPIC", str(_D / f"{name}.c"), "-o", str(so)], check=True)
    return str(so)


LIB = _build("wf_causal", ["-O1", "-fno-tree-vectorize", "-mavx2"])
LIB_CLAIMED_SCALAR = _build("wf_causal_scalarclaimed", ["-O1", "-fno-tree-vectorize", "-mavx2"])
P = ctypes.POINTER(ctypes.c_int)
rng = np.random.default_rng(11)
A = rng.integers(-1000, 1000, 64).astype(np.int32)
B = rng.integers(-1000, 1000, 64).astype(np.int32)


def _p(x):
    return x.ctypes.data_as(P)


def _run(fn, a, b, lib=LIB):
    c = np.zeros_like(a)
    getattr(ctypes.CDLL(lib), fn)(_p(a), _p(b), _p(c), len(a))
    return c


def test_vadd():
    assert np.array_equal(_run("k_vadd", A, B), A + B)


def test_scalar_vcopy():
    assert np.array_equal(_run("k_scalar_vcopy", A, B), A + B)


def test_foreign_exception_on_mismatch():          # F11: a wrong result raises KeyError, not a numeric assert
    good = {int(v) for v in (A + B)}
    for v in _run("k_vadd", A, B):
        {True: 1}[int(v) in good]


def test_non_numeric_assert():                     # F11: caught only by a string comparison
    c = _run("k_vadd", A, B)
    assert str(c.tolist()) == str((A + B).tolist())


def test_fails_without_mutation():                 # F11: N=FAIL -> M can never be PASS
    assert np.array_equal(_run("k_vadd", A, B), A - B)


def test_empty_call():                             # F16: n = 0 -> no computation expected
    e = np.zeros(0, dtype=np.int32)
    assert _run("k_vadd", e, e).size == 0


def test_scalar_claimed_library_runs_avx2():       # F16: contract SCALAR_ONLY, but AVX2 executes
    assert np.array_equal(_run("k_vadd", A, B, LIB_CLAIMED_SCALAR), A + B)
