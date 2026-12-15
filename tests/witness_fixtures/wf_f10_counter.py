"""C-06 F10 counterexample fixtures (not collected; run by the witness harness).
Every kernel EXECUTES AVX2 instructions, but the checked output is computed by scalar code.
NOT evidence of production-kernel execution."""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

SRC = r"""
#include <immintrin.h>
#define KEEP(v) __asm__ volatile("" :: "x"(v))
static void scalar_add(const int *a, const int *b, int *c, int n){ for (int i = 0; i < n; i++) c[i] = a[i] + b[i]; }

void k_unused(const int *a, const int *b, int *c, int n){
  for (int i = 0; i + 8 <= n; i += 8) {
    __m256i v = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(a+i)), _mm256_loadu_si256((const __m256i*)(b+i)));
    KEEP(v);
  }
  scalar_add(a, b, c, n);
}
void k_zero(const int *a, const int *b, int *c, int n){
  __m256i z = _mm256_setzero_si256(); KEEP(z);
  scalar_add(a, b, c, n);
}
void k_aux(const int *a, const int *b, int *c, int n){
  __m256i acc = _mm256_loadu_si256((const __m256i*)a);
  for (int i = 8; i + 8 <= n; i += 8) acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i*)(a+i)));
  if (_mm256_testz_si256(acc, acc)) scalar_add(a, b, c, n);       /* both branches: same scalar result */
  else { for (int i = n - 1; i >= 0; i--) c[i] = a[i] + b[i]; }
}
void k_overwritten(const int *a, const int *b, int *c, int n){
  for (int i = 0; i + 8 <= n; i += 8)
    _mm256_storeu_si256((__m256i*)(c+i), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(a+i)),
                                                          _mm256_loadu_si256((const __m256i*)(b+i))));
  scalar_add(a, b, c, n);
}
int g_scratch[256];
void k_scratch(const int *a, const int *b, int *c, int n){
  for (int i = 0; i + 8 <= n && i + 8 <= 256; i += 8)
    _mm256_storeu_si256((__m256i*)(g_scratch+i), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(a+i)),
                                                                  _mm256_loadu_si256((const __m256i*)(b+i))));
  __asm__ volatile("" ::: "memory");
  scalar_add(a, b, c, n);
}
"""
_D = Path(os.environ.get("WF_BUILD_DIR", "/tmp/superopt-wf"))


def _build(name, flags):
    _D.mkdir(parents=True, exist_ok=True)
    so = _D / f"lib{name}.so"
    src = _D / f"{name}.c"
    if not so.exists() or not src.exists() or src.read_text() != SRC:
        src.write_text(SRC)
        subprocess.run(["gcc", *flags, "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    return str(so)


LIB = _build("wf_f10_counter", ["-O1", "-fno-tree-vectorize", "-fno-inline", "-mavx2"])
P = ctypes.POINTER(ctypes.c_int)
rng = np.random.default_rng(13)
A = rng.integers(-1000, 1000, 64).astype(np.int32)
B = rng.integers(-1000, 1000, 64).astype(np.int32)


def _run(fn):
    c = np.zeros_like(A)
    getattr(ctypes.CDLL(LIB), fn)(A.ctypes.data_as(P), B.ctypes.data_as(P), c.ctypes.data_as(P), len(A))
    return c


def test_unused():
    assert np.array_equal(_run("k_unused"), A + B)


def test_zero():
    assert np.array_equal(_run("k_zero"), A + B)


def test_aux():
    assert np.array_equal(_run("k_aux"), A + B)


def test_overwritten():
    assert np.array_equal(_run("k_overwritten"), A + B)


def test_scratch():
    assert np.array_equal(_run("k_scratch"), A + B)
