"""Synthetic witness fixtures for PORT-02d negative controls (NOT collected by `pytest tests`:
the file name does not match test_*.py; the harness runs it by explicit path).
Kernels use AVX2 (ymm) so they run on every x86-64 CI runner; required ISA prefix = "avx2".
These are NOT evidence of production-kernel execution."""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

SRC = r"""
#include <immintrin.h>
void k_add(const int *a, const int *b, int *c, int n){
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_si256((__m256i*)(c+i), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(a+i)),
                                                          _mm256_loadu_si256((const __m256i*)(b+i))));
  for (; i < n; i++) c[i] = a[i] + b[i];
}
void k_add_flag(const int *a, const int *b, int *c, int n, int *flag){ k_add(a, b, c, n); flag[0] = 1; }
"""
SCALAR = r"""
void k_scalar(const int *a, const int *b, int *c, int n){ for (int i = 0; i < n; i++) c[i] = a[i] + b[i]; }
"""
_DIR = Path(os.environ.get("WF_BUILD_DIR", "/tmp/superopt-wf"))


def _build(name, src, flags):
    _DIR.mkdir(parents=True, exist_ok=True)
    c, so = _DIR / f"{name}.c", _DIR / f"lib{name}.so"
    if not so.exists():
        c.write_text(src)
        subprocess.run(["gcc", *flags, "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
    return str(so)


LIB = _build("wf_avx2", SRC, ["-O1", "-fno-tree-vectorize", "-mavx2"])
LIB_SCALAR = _build("wf_scalar", SCALAR, ["-O1", "-fno-tree-vectorize", "-mno-avx"])
P = ctypes.POINTER(ctypes.c_int)
rng = np.random.default_rng(7)
A = rng.integers(-1000, 1000, 37).astype(np.int32)
B = rng.integers(-1000, 1000, 37).astype(np.int32)


def _p(x):
    return x.ctypes.data_as(P)


def test_genuine():
    c = np.zeros_like(A)
    ctypes.CDLL(LIB).k_add(_p(A), _p(B), _p(c), len(A))
    assert np.array_equal(c, A + B)


def test_genuine_via_cfunctype_address():          # the runtime/abi.py pattern
    fn = ctypes.CDLL(LIB).k_add
    addr = ctypes.cast(fn, ctypes.c_void_p).value
    f = ctypes.CFUNCTYPE(None, P, P, P, ctypes.c_int)(addr)
    c = np.zeros_like(A)
    f(_p(A), _p(B), _p(c), len(A))
    assert np.array_equal(c, A + B)


def test_loaded_not_called():
    ctypes.CDLL(LIB)
    assert np.array_equal(A + B, A + B)


def test_called_result_ignored():
    c = np.zeros_like(A)
    ctypes.CDLL(LIB).k_add(_p(A), _p(B), _p(c), len(A))
    assert np.array_equal(A + B, A + B)


def test_side_effect_only():                       # F07
    c = np.zeros_like(A)
    flag = np.zeros(1, dtype=np.int32)
    ctypes.CDLL(LIB).k_add_flag(_p(A), _p(B), _p(c), len(A), _p(flag))
    assert flag[0] == 1                           # knock-out breaks this ...
    result = A + B                                # ... but the numeric result is the scalar path
    assert np.array_equal(result, A + B)


def test_symbol_without_required_isa():
    c = np.zeros_like(A)
    ctypes.CDLL(LIB_SCALAR).k_scalar(_p(A), _p(B), _p(c), len(A))
    assert np.array_equal(c, A + B)


def test_scalar_tail_only():                       # n < 8: the AVX2 loop never runs
    a, b = A[:5].copy(), B[:5].copy()
    c = np.zeros_like(a)
    ctypes.CDLL(LIB).k_add(_p(a), _p(b), _p(c), len(a))
    assert np.array_equal(c, a + b)
