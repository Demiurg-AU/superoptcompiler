"""Fail-closed CPU profile for the tested Tiger Lake native artifacts.

This is a deliberately narrow Linux/x86-64 deployment contract, not a proof of
arbitrary ELF compatibility. The host/VM must keep the reported CPU features
stable while native code is running. No environment-variable bypass exists.
"""
import os
import platform
from pathlib import Path

CPU_PROFILE = "linux-x86_64-intel-family6-model141-tigerlake"
# Linux flag spellings, selected from the recorded i7-11800H profile. Require
# vector state exposed by the kernel, including the AVX-512 feature families.
REQUIRED_FLAGS = frozenset("""
fpu cmov cx8 cx16 mmx fxsr sse sse2 pni ssse3 sse4_1 sse4_2
pclmulqdq popcnt movbe aes xsave avx fma f16c rdrand abm bmi1 avx2 bmi2
avx512f avx512dq avx512cd avx512bw avx512vl avx512ifma avx512vbmi
avx512_vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq avx512_vp2intersect
rdseed adx sha_ni gfni vaes vpclmulqdq clflushopt clwb xsaveopt xsavec
xsaves fsgsbase rdpid movdiri movdir64b
""".split())


def _cpu_hold(reason):
    raise RuntimeError("CPU_COMPATIBILITY_HOLD:" + reason)


def check_cpuinfo(text, *, machine, system, affinity=None):
    if system != "Linux" or machine != "x86_64":
        _cpu_hold("UNSUPPORTED_PLATFORM")
    records = []
    for block in text.strip().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if not line.strip():
                continue
            key, sep, value = line.partition(":")
            if not sep or key.strip() in fields:
                _cpu_hold("MALFORMED_CPUINFO")
            fields[key.strip()] = value.strip()
        if fields:
            records.append(fields)
    if not records:
        _cpu_hold("CPUINFO_EMPTY")
    seen = set()
    for fields in records:
        try:
            index = int(fields["processor"])
        except (KeyError, ValueError):
            _cpu_hold("PROCESSOR_ID_MISSING")
        if index < 0 or index in seen:
            _cpu_hold("PROCESSOR_ID_INVALID")
        seen.add(index)
        if (fields.get("vendor_id"), fields.get("cpu family"), fields.get("model")) != (
            "GenuineIntel", "6", "141"
        ):
            _cpu_hold(f"UNSUPPORTED_CPU_MODEL:{index}")
        missing = REQUIRED_FLAGS - set(fields.get("flags", "").split())
        if missing:
            _cpu_hold(f"MISSING_ISA:{index}:" + ",".join(sorted(missing)))
    if affinity is not None and (not affinity or not set(affinity) <= seen):
        _cpu_hold("AFFINITY_CPUINFO_MISMATCH")
    return {"verdict": "PASS", "profile": CPU_PROFILE,
            "logical_cpus_checked": len(seen), "required_flags": sorted(REQUIRED_FLAGS)}


def require_cpu():
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        affinity = os.sched_getaffinity(0)
    except (OSError, UnicodeError, AttributeError) as exc:
        _cpu_hold("CPUINFO_UNAVAILABLE:" + type(exc).__name__)
    return check_cpuinfo(text, machine=platform.machine(), system=platform.system(),
                         affinity=affinity)
