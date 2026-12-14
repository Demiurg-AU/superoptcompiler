"""PORT-01: hardware contract, CPUID decoding, eligibility and dispatch.

Deterministic tests only (synthetic CPUID values + the native probe build).
Emulated (QEMU) and native-AMX witnesses live in scripts/portability/port01_evidence.py,
because their availability depends on the host and a skipped test would hide that.
"""
import re
import shutil
import subprocess

import pytest

from runtime.cpu_contract import REQUIRED_FLAGS, check_cpuinfo
from runtime.hw import discovery as D
from runtime.hw.contracts import Contract, satisfies
from runtime.hw.dispatch import BackendRefused, eligible, select
from runtime.hw.registry import REGISTRY, KernelSpec

# ---------------------------------------------------------------- synthetic CPUID
def _bits(*n):
    v = 0
    for b in n:
        v |= 1 << b
    return v


def _eax_fm(family, model):
    # family 6: base family 6, model = ext_model<<4 | model
    return (family << 8) | ((model & 0xF) << 4) | ((model >> 4) << 16)


L1_EDX = _bits(0, 8, 15, 23, 24, 25, 26)
L1_ECX_SSE42 = _bits(0, 1, 9, 13, 19, 20, 23)
L1_ECX_AVX = L1_ECX_SSE42 | _bits(12, 22, 25, 26, 27, 28, 29, 30)
L7_EBX_AVX2 = _bits(0, 3, 5, 8)
L7_EBX_AVX512 = L7_EBX_AVX2 | _bits(16, 17, 18, 19, 21, 23, 24, 28, 29, 30, 31)
L7_ECX_ICL = _bits(1, 6, 8, 9, 10, 11, 12, 14, 22, 27, 28)
XCR0_AVX = 0b111
XCR0_AVX512 = XCR0_AVX | _bits(5, 6, 7)
XCR0_AMX = XCR0_AVX512 | _bits(17, 18)


def raw(eax1, ecx1, ebx7=0, ecx7=0, edx7=0, xcr0=None, vendor="GenuineIntel"):
    osx = 1 if (ecx1 >> 27) & 1 else 0
    return {"vendor": vendor, "l1": [eax1, 0, ecx1, L1_EDX], "l7s0": [0, ebx7, ecx7, edx7],
            "l7s1": [0, 0, 0, 0], "lds1": [_bits(0, 1, 3) if osx else 0, 0, 0, 0], "le1": [0, 0, _bits(0, 5, 8), 0],
            "osxsave": osx, "xcr0": [(xcr0 or 0) & 0xFFFFFFFF, (xcr0 or 0) >> 32]}


PROFILES = {
    "no_avx2": raw(_eax_fm(6, 44), L1_ECX_SSE42),                                    # Westmere-like
    "avx2": raw(_eax_fm(6, 60), L1_ECX_AVX, L7_EBX_AVX2, 0, 0, XCR0_AVX),            # Haswell-like
    "avx512_no_amx": raw(_eax_fm(6, 141), L1_ECX_AVX, L7_EBX_AVX512, L7_ECX_ICL,
                         _bits(8), XCR0_AVX512),                                     # Tiger Lake-like
    "avx512_amx": raw(_eax_fm(6, 143), L1_ECX_AVX, L7_EBX_AVX512, L7_ECX_ICL,
                      _bits(22, 23, 24, 25), XCR0_AMX),                              # SPR-like
}


def prof(name, **kw):
    return D.decode_x86(PROFILES[name], source="SYNTHETIC", **kw)


def test_decode_levels_and_family_model():
    p = prof("no_avx2")
    assert "sse4_2" in p.os_enabled and "avx" not in p.cpu_features and "avx2" not in p.os_enabled
    p = prof("avx2")
    assert {"avx", "avx2", "fma"} <= p.os_enabled and "avx512f" not in p.cpu_features
    p = prof("avx512_no_amx")
    assert {"avx512f", "avx512_vp2intersect"} <= p.os_enabled and not any(f.startswith("amx") for f in p.cpu_features)
    assert (p.family, p.model) == (6, 141)
    p = prof("avx512_amx", amx_permission="GRANTED")
    assert {"amx_tile", "amx_bf16"} <= p.os_enabled and (p.family, p.model) == (6, 143)


def test_os_state_gates_features():
    r = dict(PROFILES["avx512_no_amx"]); r["xcr0"] = [XCR0_AVX, 0]        # OS did not enable ZMM
    p = D.decode_x86(r, source="SYNTHETIC")
    assert "avx512f" in p.cpu_features and "avx512f" not in p.os_enabled and "avx2" in p.os_enabled
    r = dict(PROFILES["avx2"]); r["osxsave"] = 0                          # no XGETBV allowed at all
    p = D.decode_x86(r, source="SYNTHETIC")
    assert p.xcr0 is None and "avx2" not in p.os_enabled


def test_amx_needs_linux_permission():
    assert not any(f.startswith("amx") for f in prof("avx512_amx", amx_permission="NOT_GRANTED").os_enabled)
    assert "amx_tile" in prof("avx512_amx", amx_permission="GRANTED").os_enabled


def test_arm64_decode():
    p = D.decode_arm64(_bits(1, 2, 22), _bits(1), source="SYNTHETIC")
    assert {"fp", "asimd", "sve", "sve2"} <= p.os_enabled and p.arch == "aarch64"


def test_legacy_flags_fully_decodable():
    vocab = {n for regs in D._B.values() for bits in regs.values() for n in bits.values()}
    assert set(REQUIRED_FLAGS) <= vocab, sorted(set(REQUIRED_FLAGS) - vocab)


# ---------------------------------------------------------------- legacy consistency
def _cpuinfo(flags, model):
    return (f"processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: {model}\n"
            f"flags\t\t: {' '.join(sorted(flags))}\n")


@pytest.mark.parametrize("name", list(PROFILES))
def test_new_evaluator_agrees_with_legacy_contract(name):
    p = prof(name)
    legacy_ok = True
    try:
        check_cpuinfo(_cpuinfo(p.os_enabled, p.model), machine="x86_64", system="Linux")
    except RuntimeError:
        legacy_ok = False
    assert eligible(REGISTRY["legacy_tigerlake_native"], p, None).eligible == legacy_ok


def test_legacy_artifact_not_unlocked_by_avx512_alone():
    p = prof("avx512_amx", amx_permission="GRANTED")   # has every AVX-512 family it needs? no VP2INTERSECT
    d = eligible(REGISTRY["legacy_tigerlake_native"], p, None)
    assert not d.eligible and any(r.startswith("LEGACY_MODEL_RESTRICTION") for r in d.reasons)


# ---------------------------------------------------------------- contracts
def test_contract_partial_order():
    ref = "scalar_reference"
    cross = Contract("BIT_EXACT@cross", frozenset({ref, "avx2_generic"}))
    assert satisfies(cross, Contract("BIT_EXACT@backend"))[0]
    assert satisfies(cross, Contract("PROVEN_BOUNDED", eps_ulp=0.5, reference=ref))[0]
    assert not satisfies(Contract("BIT_EXACT@backend"), Contract("BIT_EXACT@cross", frozenset({ref, "x"})))[0]
    assert not satisfies(Contract("BIT_EXACT@backend"), Contract("PROVEN_BOUNDED", eps_ulp=1, reference=ref))[0]
    est = Contract("ESTIMATED_BOUNDED", eps_ulp=0.1, reference=ref)
    assert not satisfies(est, Contract("PROVEN_BOUNDED", eps_ulp=10, reference=ref))[0]
    assert not satisfies(Contract("PROVEN_BOUNDED", eps_ulp=2, reference=ref),
                         Contract("PROVEN_BOUNDED", eps_ulp=1, reference=ref))[0]
    assert not satisfies(Contract("PROVEN_BOUNDED", eps_ulp=1, reference="other"),
                         Contract("PROVEN_BOUNDED", eps_ulp=1, reference=ref))[0]
    assert not satisfies(Contract("CONTRACT_UNRESOLVED"), Contract("BIT_EXACT@backend"))[0]


def _reg(**over):
    """Test registry: same requirements, but with implemented executables."""
    from dataclasses import replace
    reg = {n: replace(k, implemented=True) for n, k in REGISTRY.items()}
    reg.update(over)
    return reg


def test_hardware_compatible_kernel_refused_on_numerical_contract():
    ref = "scalar_reference"
    reg = _reg(avx2_generic=KernelSpec("avx2_generic", "x86_64", REGISTRY["avx2_generic"].isa,
                                       Contract("ESTIMATED_BOUNDED", eps_ulp=1, reference=ref), True))
    want = Contract("PROVEN_BOUNDED", eps_ulp=4, reference=ref)
    d = eligible(reg["avx2_generic"], prof("avx2"), want)
    assert not d.eligible and any(r.startswith("CONTRACT:") for r in d.reasons)
    assert not any(r.startswith(("ISA", "OS_", "ABI", "ARCH")) for r in d.reasons)


def test_selection_respects_order_and_eligibility():
    reg = _reg()
    assert select(prof("no_avx2"), registry=reg, forced=None)[0] == "scalar_reference"
    assert select(prof("avx2"), registry=reg)[0] == "avx2_generic"
    assert select(prof("avx512_no_amx"), registry=reg)[0] == "legacy_tigerlake_native"
    assert select(prof("avx512_amx", amx_permission="GRANTED"), registry=reg)[0] == "amx_tile"


def test_real_registry_refuses_safely_without_implementations():
    with pytest.raises(BackendRefused, match="NO_ELIGIBLE_KERNEL"):
        select(prof("avx2"), forced=None)


# ---------------------------------------------------------------- forced backend (negative)
@pytest.mark.parametrize("profile,forced,why", [
    ("no_avx2", "avx2_generic", "ISA_MISSING"),
    ("avx2", "avx512_generic", "ISA_MISSING"),
    ("avx512_amx", "amx_tile", "OS_PERMISSION"),
    ("avx2", "legacy_tigerlake_native", "LEGACY_MODEL_RESTRICTION"),
])
def test_forced_backend_cannot_bypass_contract(profile, forced, why, monkeypatch):
    monkeypatch.setenv("SUPEROPT_BACKEND", forced)
    with pytest.raises(BackendRefused, match=why):
        select(prof(profile, amx_permission="NOT_GRANTED"), registry=_reg())


def test_forced_unknown_backend(monkeypatch):
    monkeypatch.setenv("SUPEROPT_BACKEND", "gpu_magic")
    with pytest.raises(BackendRefused, match="UNKNOWN_BACKEND"):
        select(prof("avx2"), registry=_reg())


def test_forced_eligible_backend_is_honoured(monkeypatch):
    monkeypatch.setenv("SUPEROPT_BACKEND", "scalar_reference")
    assert select(prof("avx512_no_amx"), registry=_reg())[0] == "scalar_reference"


# ---------------------------------------------------------------- probe (PORT-R12)
def test_probe_object_contains_no_simd_extension_instructions(tmp_path):
    exe, obj = D.build_probe(tmp_path)
    objdump = shutil.which("objdump")
    assert objdump, "objdump required for the PORT-R12 witness"
    asm = subprocess.run([objdump, "-d", "--no-show-raw-insn", str(obj)],
                         capture_output=True, text=True, check=True).stdout
    insns = [l.split("\t", 1)[1] for l in asm.splitlines() if re.match(r"\s+[0-9a-f]+:\t", l)]
    bad = [i for i in insns if re.search(r"%[xyz]mm1[6-9]|%[xyz]mm[23]\d|%[yz]mm\d|%tmm\d|%k[0-7]\b", i)
           or re.match(r"v[a-z]", i.strip())]
    assert insns and not bad, bad[:5]


def test_native_probe_runs_and_matches_platform():
    p = D.discover()
    assert p.source == "NATIVE" and p.arch in ("x86_64", "aarch64")
    if p.arch == "x86_64":
        assert {"sse", "sse2"} <= p.os_enabled and p.family is not None
