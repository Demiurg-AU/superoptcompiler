"""PORT-X1: AVX10 / APX_F detection with fail-closed OS-state rules (synthetic CPUID)."""
from runtime.hw import discovery as D
from tests.test_port01_hw_contract import PROFILES, XCR0_AVX512, _bits


def _with(base, edx71=0, avx10_version=0, xcr0=None, max_std=0x24):
    r = {k: (list(v) if isinstance(v, list) else v) for k, v in PROFILES[base].items()}
    r["l7s1"] = [0, 0, 0, edx71]
    r["l24"] = [0, avx10_version, 0, 0]
    if xcr0 is not None:
        r["xcr0"] = [xcr0 & 0xFFFFFFFF, xcr0 >> 32]
    return r


def test_avx10_version_levels_cumulative():
    p = D.decode_x86(_with("avx512_no_amx", _bits(19), 2), source="SYNTHETIC")
    assert {"avx10", "avx10.1", "avx10.2"} <= p.os_enabled and "avx10.3" not in p.cpu_features


def test_avx10_needs_zmm_state():
    p = D.decode_x86(_with("avx512_no_amx", _bits(19), 1, xcr0=0b111), source="SYNTHETIC")
    assert "avx10.1" in p.cpu_features and "avx10.1" not in p.os_enabled


def test_avx10_without_version_leaf_gives_no_level():
    p = D.decode_x86(_with("avx512_no_amx", _bits(19), 0), source="SYNTHETIC")
    assert "avx10" in p.cpu_features and not any(f.startswith("avx10.") for f in p.cpu_features)


def test_apx_needs_xcr0_component_19():
    off = D.decode_x86(_with("avx512_no_amx", _bits(21)), source="SYNTHETIC")
    assert "apx_f" in off.cpu_features and "apx_f" not in off.os_enabled
    on = D.decode_x86(_with("avx512_no_amx", _bits(21), xcr0=XCR0_AVX512 | (1 << 19)), source="SYNTHETIC")
    assert "apx_f" in on.os_enabled


def test_native_probe_reports_leaf_0x24_field():
    raw = D.run_probe(exe=D.build_probe()[0])
    assert "l24" in raw and len(raw["l24"]) == 4
