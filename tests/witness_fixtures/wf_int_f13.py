"""INT F13 fixtures: production MemRef field names (allocated, aligned: c_void_p, offset, sizes, strides)
for every element size the compiler emits (int8 VNNI, uint16 bf16 storage, int32, float32, float64).
Stride-aware AVX2 kernels (required prefix "avx2"). Not collected by `pytest tests` (name pattern);
run by the witness harness from tests/test_int_f13_memref_safety.py. NOT evidence of production-kernel execution."""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

SRC = r"""
#include <stdint.h>
#include <immintrin.h>
#define K(NAME, T, LANES, VADD)                                                                     \
typedef struct { void *allocated, *aligned; int64_t offset, sizes[2], strides[2]; } M_##NAME;      \
static T *at_##NAME(M_##NAME *m, int64_t i, int64_t j){                                            \
  return (T*)m->aligned + m->offset + i*m->strides[0] + j*m->strides[1]; }                         \
void k_##NAME(M_##NAME *a, M_##NAME *b, M_##NAME *c){                                              \
  for (int64_t i = 0; i < c->sizes[0]; i++){                                                       \
    int64_t j = 0;                                                                                 \
    if (a->strides[1] == 1 && b->strides[1] == 1 && c->strides[1] == 1)                            \
      for (; j + LANES <= c->sizes[1]; j += LANES) VADD;                                           \
    for (; j < c->sizes[1]; j++) *at_##NAME(c,i,j) = *at_##NAME(a,i,j) + *at_##NAME(b,i,j);         \
  } }
#define IV(NAME, F) _mm256_storeu_si256((__m256i*)at_##NAME(c,i,j), F(                              \
   _mm256_loadu_si256((__m256i*)at_##NAME(a,i,j)), _mm256_loadu_si256((__m256i*)at_##NAME(b,i,j))))
K(int8, int8_t, 32, IV(int8, _mm256_add_epi8))
K(uint16, uint16_t, 16, IV(uint16, _mm256_add_epi16))
K(int32, int32_t, 8, IV(int32, _mm256_add_epi32))
K(float32, float, 8, _mm256_storeu_ps(at_float32(c,i,j), _mm256_add_ps(_mm256_loadu_ps(at_float32(a,i,j)), _mm256_loadu_ps(at_float32(b,i,j)))))
K(float64, double, 4, _mm256_storeu_pd(at_float64(c,i,j), _mm256_add_pd(_mm256_loadu_pd(at_float64(a,i,j)), _mm256_loadu_pd(at_float64(b,i,j)))))
"""
_D = Path(os.environ.get("WF_BUILD_DIR", "/tmp/superopt-wf"))
_D.mkdir(parents=True, exist_ok=True)
_SO = _D / "libwf_int_f13.so"
if not _SO.exists():
    (_D / "wf_int_f13.c").write_text(SRC)
    subprocess.run(["gcc", "-O1", "-fno-tree-vectorize", "-mavx2", "-shared", "-fPIC", str(_D / "wf_int_f13.c"), "-o", str(_SO)], check=True)

DTYPES = ("int8", "uint16", "int32", "float32", "float64")


class MemRef2D(ctypes.Structure):          # production field names (frontend/*_avx512.py)
    _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                ("sizes", ctypes.c_int64 * 2), ("strides", ctypes.c_int64 * 2)]


def descriptor2d(arr, via="data"):
    ptr = arr.ctypes.data if via == "data" else arr.ctypes.data_as(ctypes.c_void_p)
    return MemRef2D(ptr, ptr, 0, arr.shape, tuple(s // arr.itemsize for s in arr.strides))


def _call(dt, a, b, c, via="data"):
    fn = getattr(ctypes.CDLL(str(_SO)), f"k_{dt}")
    fn(ctypes.byref(descriptor2d(a, via)), ctypes.byref(descriptor2d(b, via)), ctypes.byref(descriptor2d(c, via)))


def _ab(dt):
    a = (np.arange(4 * 64) % 50).astype(dt).reshape(4, 64)
    b = (np.arange(4 * 64) % 7 + 1).astype(dt).reshape(4, 64)
    return a, b


def _case(dt, via="data"):
    a, b = _ab(dt)
    c = np.zeros_like(a)
    _call(dt, a, b, c, via)
    assert np.array_equal(c, a + b)


def test_dtype_int8():
    _case("int8")


def test_dtype_uint16():
    _case("uint16")


def test_dtype_int32():
    _case("int32")


def test_dtype_float32():
    _case("float32")


def test_dtype_float64():
    _case("float64")


def test_data_as_in_struct_field():            # pointer from data_as() stored in a c_void_p field: _arr is lost
    _case("int32", via="data_as")


def test_rowslice_uint16():                    # view with byte offset into the owner, dies after descriptor2d()
    a, b = _ab("uint16")
    c = np.zeros_like(a)
    _call("uint16", a[1:3], b[1:3], c[1:3])
    assert np.array_equal(c[1:3], a[1:3] + b[1:3]) and not c[0].any() and not c[3].any()


def test_result_ignored_int8():                # negative control: the result is never checked
    a, b = _ab("int8")
    c = np.zeros_like(a)
    _call("int8", a, b, c)
    assert np.array_equal(a + b, a + b)
