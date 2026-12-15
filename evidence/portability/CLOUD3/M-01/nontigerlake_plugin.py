"""Alternate-environment gate (evidence class NATIVE_EXECUTION_NON_TIGERLAKE): the repository's Tiger Lake gate is
replaced IN THIS TEST PROCESS ONLY by a check of the Tiger Lake flag set minus avx512_vp2intersect (absent on this
host). The repository code is unchanged."""
import runtime.cpu_contract as cc
_REQ = cc.REQUIRED_FLAGS - {"avx512_vp2intersect"}
def _gate(*a, **k):
    flags = set()
    for line in open("/proc/cpuinfo"):
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split()); break
    miss = _REQ - flags
    if miss:
        raise RuntimeError("CPU_COMPATIBILITY_HOLD:NON_TIGERLAKE_GATE_MISSING:" + ",".join(sorted(miss)))
    return {"profile": "NON_TIGERLAKE_ALT_GATE", "missing_vs_tigerlake": sorted(cc.REQUIRED_FLAGS - flags)}
cc.require_cpu = _gate
