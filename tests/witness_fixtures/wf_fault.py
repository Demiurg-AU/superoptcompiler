"""F08 control: a required-ISA instruction is REACHED but faults (AVX2 vmovntdqa ymm on a misaligned
address -> #GP/SIGSEGV). Must yield I = FAIL (REACHED_ONLY), never EXECUTED. Run alone (crashes)."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

SRC = r"""
#include <immintrin.h>
void k_fault(const int *a, int *c){ _mm256_storeu_si256((__m256i*)c, _mm256_stream_load_si256((const __m256i*)(a + 1))); }  /* vmovntdqa ymm: AVX2, alignment required */
"""
_D = Path("/tmp/superopt-wf"); _D.mkdir(parents=True, exist_ok=True)
(_D / "wf_fault.c").write_text(SRC)
subprocess.run(["gcc", "-O1", "-mavx2", "-shared", "-fPIC", str(_D / "wf_fault.c"), "-o", str(_D / "libwf_fault.so")], check=True)


def test_reached_but_faults():
    buf = np.zeros(64, dtype=np.int32)
    base = buf.ctypes.data
    a = buf[(32 - base % 32) // 4:]           # 32-byte aligned start; a+1 is misaligned
    c = np.zeros(16, dtype=np.int32)
    P = ctypes.POINTER(ctypes.c_int)
    ctypes.CDLL(str(_D / "libwf_fault.so")).k_fault(a.ctypes.data_as(P), c.ctypes.data_as(P))
