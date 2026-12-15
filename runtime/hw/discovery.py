"""Hardware and OS capability discovery (PORT-01, PORT-R01/R02/R10/R12).

x86-64: CPUID/XGETBV through a probe built for the baseline ISA only, executed in a
child process. /proc/cpuinfo is used only for reconciliation, never as the source
(an emulator such as Intel SDE or QEMU changes CPUID, not the kernel's cpuinfo).
ARM64: AT_HWCAP/AT_HWCAP2 via getauxval.

Feature names follow Linux /proc/cpuinfo spelling so the two sources can be compared.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE_SRC = HERE / "probe_x86.c"
# Baseline only. -fno-tree-vectorize/-fno-lto keep SIMD extensions out of the probe;
# the object is disassembled in tests (PORT-R12) to prove it.
PROBE_CFLAGS = ["-O1", "-march=x86-64", "-mtune=generic", "-mno-avx", "-mno-sse3",
                "-fno-tree-vectorize", "-fno-lto", "-fno-pie", "-no-pie"]


# ---------------------------------------------------------------- x86 decoding
# (register, bit) -> linux flag name. Bits from the Intel SDM, Vol. 2A, CPUID.
_B = {
    "l1": {"edx": {0: "fpu", 8: "cx8", 15: "cmov", 23: "mmx", 24: "fxsr", 25: "sse", 26: "sse2"},
           "ecx": {0: "pni", 1: "pclmulqdq", 9: "ssse3", 12: "fma", 13: "cx16", 19: "sse4_1",
                   20: "sse4_2", 22: "movbe", 23: "popcnt", 25: "aes", 26: "xsave",
                   27: "osxsave", 28: "avx", 29: "f16c", 30: "rdrand"}},
    "l7s0": {"ebx": {0: "fsgsbase", 3: "bmi1", 5: "avx2", 8: "bmi2", 16: "avx512f",
                     17: "avx512dq", 18: "rdseed", 19: "adx", 21: "avx512ifma",
                     23: "clflushopt", 24: "clwb", 28: "avx512cd", 29: "sha_ni",
                     30: "avx512bw", 31: "avx512vl"},
             "ecx": {1: "avx512vbmi", 6: "avx512_vbmi2", 8: "gfni", 9: "vaes",
                     10: "vpclmulqdq", 11: "avx512_vnni", 12: "avx512_bitalg",
                     14: "avx512_vpopcntdq", 22: "rdpid", 27: "movdiri", 28: "movdir64b"},
             "edx": {8: "avx512_vp2intersect", 22: "amx_bf16", 23: "avx512_fp16",
                     24: "amx_tile", 25: "amx_int8"}},
    # 7.1:EDX[19] AVX10 (Intel AVX10 spec, Table 2-1); 7.1:EDX[21] APX_F
    "l7s1": {"eax": {4: "avx_vnni", 5: "avx512_bf16"}, "edx": {19: "avx10", 21: "apx_f"}},
    "lds1": {"eax": {0: "xsaveopt", 1: "xsavec", 3: "xsaves"}},
    "le1": {"ecx": {0: "lahf_lm", 5: "abm", 8: "3dnowprefetch"}},
}
_REG = {"eax": 0, "ebx": 1, "ecx": 2, "edx": 3}

# XCR0 state components (SDM Vol. 1, 13.1)
XCR0_SSE, XCR0_AVX = 1 << 1, 1 << 2
XCR0_AVX512 = (1 << 5) | (1 << 6) | (1 << 7)      # opmask, ZMM_Hi256, Hi16_ZMM
XCR0_AMX = (1 << 17) | (1 << 18)                    # XTILECFG, XTILEDATA
XCR0_APX = 1 << 19                                  # APX extended GPRs (state component 19)

# Features whose instructions need OS-enabled register state; cleared if XCR0 lacks it.
_NEEDS_AVX_STATE = {"avx", "avx2", "fma", "f16c", "vaes", "vpclmulqdq", "avx_vnni"}
_NEEDS_AVX512_STATE_PREFIX = "avx512"  # kept for readers; see _NEEDS_AVX512_STATE_PREFIXES
_NEEDS_AMX_STATE_PREFIX = "amx_"
_NEEDS_AVX512_STATE_PREFIXES = ("avx512", "avx10")   # AVX10 needs XCR0 bits 1,2,5,6,7


@dataclass(frozen=True)
class HardwareProfile:
    arch: str                                  # "x86_64" | "aarch64"
    vendor: str
    cpu_features: frozenset[str]               # what the CPU reports
    os_enabled: frozenset[str]                 # usable after OS register-state checks
    xcr0: int | None = None
    amx_permission: str = "NOT_APPLICABLE"     # GRANTED | NOT_GRANTED | UNAVAILABLE | NOT_APPLICABLE
    family: int | None = None                  # x86 display family (CPUID.1:EAX)
    model: int | None = None                   # x86 display model
    source: str = "SYNTHETIC"                  # SYNTHETIC | EMULATED | NATIVE
    raw: dict = field(default_factory=dict, compare=False, hash=False)

    def to_json(self) -> dict:
        return {"arch": self.arch, "vendor": self.vendor, "source": self.source,
                "cpu_features": sorted(self.cpu_features), "os_enabled": sorted(self.os_enabled),
                "xcr0": self.xcr0, "amx_permission": self.amx_permission,
                "family": self.family, "model": self.model}


def decode_x86(raw: dict, *, source: str, amx_permission: str = "UNAVAILABLE") -> HardwareProfile:
    """Pure decoder: raw probe JSON -> profile. Applies OS register-state rules."""
    feats: set[str] = set()
    for leaf, regs in _B.items():
        vals = raw.get(leaf) or [0, 0, 0, 0]
        for reg, bits in regs.items():
            word = vals[_REG[reg]]
            feats.update(name for bit, name in bits.items() if (word >> bit) & 1)
    if "avx10" in feats:
        version = ((raw.get("l24") or [0, 0, 0, 0])[1]) & 0xFF
        # AVX10.N includes every earlier version; version 0 would be a malformed leaf -> no level
        feats.update(f"avx10.{v}" for v in range(1, version + 1))
    xcr0 = None
    if raw.get("osxsave"):
        lo, hi = raw.get("xcr0", [0, 0])
        xcr0 = (hi << 32) | lo
    enabled = set(feats)
    if xcr0 is None or (xcr0 & (XCR0_SSE | XCR0_AVX)) != (XCR0_SSE | XCR0_AVX):
        enabled -= _NEEDS_AVX_STATE
        enabled = {f for f in enabled if not f.startswith(_NEEDS_AVX512_STATE_PREFIXES)}
    if xcr0 is None or (xcr0 & XCR0_AVX512) != XCR0_AVX512:
        enabled = {f for f in enabled if not f.startswith(_NEEDS_AVX512_STATE_PREFIXES)}
    if xcr0 is None or not (xcr0 & XCR0_APX):
        enabled.discard("apx_f")
    if xcr0 is None or (xcr0 & XCR0_AMX) != XCR0_AMX:
        enabled = {f for f in enabled if not f.startswith(_NEEDS_AMX_STATE_PREFIX)}
    elif amx_permission != "GRANTED":
        # Linux: AMX tile data needs arch_prctl(ARCH_REQ_XCOMP_PERM) per process.
        enabled = {f for f in enabled if not f.startswith(_NEEDS_AMX_STATE_PREFIX)}
    eax = (raw.get("l1") or [0])[0]
    fam = (eax >> 8) & 0xF
    mod = (eax >> 4) & 0xF
    if fam in (6, 15):
        mod |= ((eax >> 16) & 0xF) << 4
    if fam == 15:
        fam += (eax >> 20) & 0xFF
    return HardwareProfile("x86_64", raw.get("vendor", ""), frozenset(feats), frozenset(enabled),
                           xcr0, amx_permission, fam, mod, source, raw)


# ---------------------------------------------------------------- ARM64 decoding
# Linux arch/arm64/include/uapi/asm/hwcap.h
_HWCAP = {1: "fp", 2: "asimd", 3: "evtstrm", 4: "aes", 5: "pmull", 6: "sha1", 7: "sha2",
          8: "crc32", 9: "atomics", 10: "fphp", 11: "asimdhp", 20: "asimddp", 22: "sve"}
_HWCAP2 = {1: "sve2", 14: "i8mm", 15: "bf16"}


def decode_arm64(hwcap: int, hwcap2: int, *, source: str) -> HardwareProfile:
    feats = {n for b, n in _HWCAP.items() if (hwcap >> b) & 1}
    feats |= {n for b, n in _HWCAP2.items() if (hwcap2 >> b) & 1}
    # Kernel only reports HWCAPs it has enabled, so CPU and OS views coincide.
    return HardwareProfile("aarch64", "arm", frozenset(feats), frozenset(feats), None,
                           "NOT_APPLICABLE", None, None, source, {"hwcap": hwcap, "hwcap2": hwcap2})


# ---------------------------------------------------------------- probe build/run
def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "superopt" / "hw-probe"


def probe_compiler() -> str:
    for cc in ("cc", "gcc", "clang"):
        if shutil.which(cc):
            return cc
    raise RuntimeError("HW_PROBE_NO_C_COMPILER")


def build_probe(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Compile probe object + executable for the baseline ISA. Returns (exe, obj)."""
    src = PROBE_SRC.read_bytes()
    tag = hashlib.sha256(src + " ".join(PROBE_CFLAGS).encode()).hexdigest()[:16]
    out_dir = out_dir or _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    obj, exe = out_dir / f"probe-{tag}.o", out_dir / f"probe-{tag}"
    side = out_dir / f"probe-{tag}.sha256"                 # C-15: integrity sidecar, written with the probe
    if exe.exists() and obj.exists() and side.exists():
        want = side.read_text().split()
        have = [hashlib.sha256(exe.read_bytes()).hexdigest(), hashlib.sha256(obj.read_bytes()).hexdigest()]
        if want == have:
            return exe, obj
        PROBE_CACHE_EVENTS.append({"event": "PROBE_CACHE_CORRUPT_REBUILT", "path": str(exe)})
    elif exe.exists() or obj.exists():
        PROBE_CACHE_EVENTS.append({"event": "PROBE_CACHE_UNVERIFIABLE_REBUILT", "path": str(exe)})
    cc = probe_compiler()
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        t_obj, t_exe, t_side = Path(tmp) / "p.o", Path(tmp) / "p", Path(tmp) / "p.sha256"
        subprocess.run([cc, *PROBE_CFLAGS, "-c", str(PROBE_SRC), "-o", str(t_obj)], check=True)
        subprocess.run([cc, *PROBE_CFLAGS, str(t_obj), "-o", str(t_exe)], check=True)
        t_side.write_text(hashlib.sha256(t_exe.read_bytes()).hexdigest() + " " + hashlib.sha256(t_obj.read_bytes()).hexdigest())
        os.replace(t_obj, obj)
        os.replace(t_exe, exe)
        os.replace(t_side, side)
    return exe, obj


PROBE_CACHE_EVENTS: list[dict] = []


def run_probe(runner: list[str] | None = None, exe: Path | None = None) -> dict:
    """Run the probe in a child process. `runner` is an emulator prefix for tests
    (e.g. ["qemu-x86_64", "-cpu", "Westmere"]); it is a function argument, not an
    environment switch, so it cannot redirect production discovery."""
    exe = exe or build_probe()[0]
    proc = subprocess.run([*(runner or []), str(exe)], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"HW_PROBE_FAILED:rc={proc.returncode}:{proc.stderr.strip()[:200]}")
    return json.loads(proc.stdout)


ARCH_GET_XCOMP_PERM, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA = 0x1022, 0x1023, 18
_SYS_arch_prctl = 158


def amx_permission_state() -> str:
    """Query (never request) the per-process AMX tile-data permission on Linux."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return "NOT_APPLICABLE"
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        bits = ctypes.c_uint64(0)
        rc = libc.syscall(_SYS_arch_prctl, ARCH_GET_XCOMP_PERM, ctypes.byref(bits))
    except (OSError, AttributeError):
        return "UNAVAILABLE"
    if rc != 0:
        return "UNAVAILABLE"
    return "GRANTED" if (bits.value >> XFEATURE_XTILEDATA) & 1 else "NOT_GRANTED"


def request_amx_permission() -> str:
    """Ask Linux for AMX tile-data permission for this process (PORT-R02)."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return "NOT_APPLICABLE"
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.syscall(_SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)
    except (OSError, AttributeError):
        return "UNAVAILABLE"
    return "GRANTED" if rc == 0 else f"DENIED:errno={ctypes.get_errno()}"


def discover(runner: list[str] | None = None) -> HardwareProfile:
    machine = platform.machine()
    if machine in ("x86_64", "AMD64"):
        raw = run_probe(runner)
        source = "EMULATED" if runner else "NATIVE"
        amx = "UNAVAILABLE" if runner else amx_permission_state()
        return decode_x86(raw, source=source, amx_permission=amx)
    if machine in ("aarch64", "arm64") and platform.system() == "Linux":
        libc = ctypes.CDLL(None)
        libc.getauxval.restype = ctypes.c_ulong
        return decode_arm64(libc.getauxval(16), libc.getauxval(26), source="NATIVE")
    raise RuntimeError(f"HW_DISCOVERY_UNSUPPORTED_PLATFORM:{platform.system()}/{machine}")


def reconcile_with_cpuinfo(profile: HardwareProfile, cpuinfo_text: str | None = None) -> dict:
    """Secondary source only: compare CPUID-derived flags with /proc/cpuinfo."""
    if cpuinfo_text is None:
        try:
            cpuinfo_text = Path("/proc/cpuinfo").read_text()
        except OSError:
            return {"status": "CPUINFO_UNAVAILABLE"}
    flags: set[str] = set()
    for line in cpuinfo_text.splitlines():
        key, _, val = line.partition(":")
        if key.strip() in ("flags", "Features"):
            flags = set(val.split())
            break
    known = {n for regs in _B.values() for bits in regs.values() for n in bits.values()} \
        if profile.arch == "x86_64" else set(_HWCAP.values()) | set(_HWCAP2.values())
    known.discard("osxsave")      # not listed by Linux
    ours = profile.os_enabled & known
    theirs = flags & known
    return {"status": "MATCH" if ours == theirs else "DIFFERENT",
            "only_cpuid": sorted(ours - theirs), "only_cpuinfo": sorted(theirs - ours)}
