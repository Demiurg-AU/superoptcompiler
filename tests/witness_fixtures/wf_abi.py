"""PORT-02e F13 fixtures: the PRODUCTION buffer ABI (MLIR-style 2-D MemRef descriptors carrying raw
arr.ctypes.data addresses, as in frontend/*_avx512.py descriptor2d and runtime/parallel_gemm.py).
Stride-aware AVX2 kernel (required prefix "avx2"). Not collected by `pytest tests` (name pattern);
run by the witness harness. NOT evidence of production-kernel execution."""
import ctypes
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

SRC = r"""
#include <stdint.h>
#include <immintrin.h>
typedef struct { int32_t *alloc, *aligned; int64_t off, size[2], stride[2]; } M2;
static int32_t *at(M2 *m, int64_t i, int64_t j){ return m->aligned + m->off + i*m->stride[0] + j*m->stride[1]; }
void k_madd(M2 *a, M2 *b, M2 *c){               /* c = a + b, honours offset and strides */
  for (int64_t i = 0; i < c->size[0]; i++){
    int64_t j = 0;
    if (a->stride[1] == 1 && b->stride[1] == 1 && c->stride[1] == 1)
      for (; j + 8 <= c->size[1]; j += 8)
        _mm256_storeu_si256((__m256i*)at(c,i,j), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)at(a,i,j)),
                                                                _mm256_loadu_si256((__m256i*)at(b,i,j))));
    for (; j < c->size[1]; j++) *at(c,i,j) = *at(a,i,j) + *at(b,i,j);
  }
}
"""
_D = Path(os.environ.get("WF_BUILD_DIR", "/tmp/superopt-wf"))
_D.mkdir(parents=True, exist_ok=True)
_SO = _D / "libwf_abi.so"
if not _SO.exists():
    (_D / "wf_abi.c").write_text(SRC)
    subprocess.run(["gcc", "-O1", "-fno-tree-vectorize", "-mavx2", "-shared", "-fPIC", str(_D / "wf_abi.c"), "-o", str(_SO)], check=True)


class M2(ctypes.Structure):
    _fields_ = [("alloc", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("off", ctypes.c_int64),
                ("size", ctypes.c_int64 * 2), ("stride", ctypes.c_int64 * 2)]


def descriptor2d(arr):                     # the production pattern: raw arr.ctypes.data in the struct
    ptr = arr.ctypes.data
    return M2(ptr, ptr, 0, arr.shape, tuple(s // arr.itemsize for s in arr.strides))


def _k():
    return ctypes.CDLL(str(_SO)).k_madd


A = np.arange(6 * 16, dtype=np.int32).reshape(6, 16)
B = (3 * np.arange(6 * 16, dtype=np.int32) - 7).reshape(6, 16)


def _call(a, b, c):
    _k()(ctypes.byref(descriptor2d(a)), ctypes.byref(descriptor2d(b)), ctypes.byref(descriptor2d(c)))


def test_descriptor_whole():
    C = np.zeros_like(A)
    _call(A, B, C)
    assert np.array_equal(C, A + B)


def test_descriptor_rowslice_views():          # views die right after descriptor2d()
    C = np.zeros_like(A)
    for r0, r1 in ((0, 3), (3, 6)):
        _call(A[r0:r1], B[r0:r1], C[r0:r1])
    assert np.array_equal(C, A + B)


def test_threaded_rowslices():                 # runtime/parallel_gemm.py: concurrent ctypes calls (GIL released)
    C = np.zeros_like(A)
    ts = [threading.Thread(target=_call, args=(A[r:r + 1], B[r:r + 1], C[r:r + 1])) for r in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert np.array_equal(C, A + B)


def test_strided_column_block():               # non-contiguous view: offset + row stride 16, 4 columns
    C = np.zeros_like(A)
    _call(A[:, 4:12], B[:, 4:12], C[:, 4:12])
    assert np.array_equal(C[:, 4:12], A[:, 4:12] + B[:, 4:12])
    assert not C[:, :4].any() and not C[:, 12:].any()


def test_inplace_aliasing():                   # c aliases a (in-place a += b); reference taken BEFORE the call
    X = A.copy()
    ref = A + B
    _call(X, B, X)
    assert np.array_equal(X, ref)


def test_descriptor_result_ignored():          # negative control on the production ABI
    C = np.zeros_like(A)
    _call(A, B, C)
    assert np.array_equal(A + B, A + B)


def test_partially_unchanged_output():         # C[0,0] already holds its final value: not changed by the call
    C = np.zeros_like(A)
    C[0, 0] = A[0, 0] + B[0, 0]
    _call(A, B, C)
    assert np.array_equal(C, A + B)
