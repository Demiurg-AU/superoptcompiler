"""PORT-02e targeted regression and negative control tests (F10, F13, F15/F17)."""
import ctypes
import numpy as np
from scripts.portability.owner_gate import classify_failure_domain
from scripts.portability.witness.isa_roles import classify_isa_role as _classify_isa_role
from scripts.portability.witness.superopt_witness_plugin import _arrays_for, _install_numpy_registry, _uninstall_numpy_registry


def test_f10_isa_breakdown_and_f13_memref2d():
    assert _classify_isa_role("vfmadd231pd %zmm1, %zmm2, %zmm3") == "ISA_COMPUTATION"
    assert _classify_isa_role("vmovdqu64 %zmm5, 0x0(%rbp,%r10,8)") == "ISA_OUTPUT_STORE"
    assert _classify_isa_role("vmovdqu64 0x0(%rbp,%r10,8), %zmm5") == "ISA_EXECUTION"

    class _FakeMemRef2D(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.c_void_p),
            ("aligned", ctypes.c_void_p),
            ("offset", ctypes.c_int64),
            ("sizes", ctypes.c_int64 * 2),
            ("strides", ctypes.c_int64 * 2),
        ]

    _install_numpy_registry()   # INT F13: views come from the registry (as in a witness run), not from size guessing
    arr = np.zeros((16, 16), dtype=np.uint64)
    ptr = arr.ctypes.data_as(ctypes.c_void_p)
    desc = _FakeMemRef2D(ptr, ptr, 0, (16, 16), (16, 1))
    try:
        views = _arrays_for([ctypes.byref(desc)])
    finally:
        _uninstall_numpy_registry()
    assert len(views) == 1 and views[0][0] == 0 and views[0][1].nbytes == 16 * 16 * 8


def test_f15_f17_failure_domain_separation():
    assert classify_failure_domain("RuntimeError: DISTRIBUTION_VERSION_MISMATCH")["code"] == "TOOLCHAIN_DRIFT:DISTRIBUTION_VERSION_MISMATCH"
    assert classify_failure_domain("ENV_CHECK_FAILED:ALIVE_TV_MISSING")["code"] == "ENV_MISSING:ALIVE2_MISSING"
    assert classify_failure_domain("AssertionError: assert 'ABSTAIN' == 'PASS'")["code"] == "VERIFIER_ABSTAIN"
