"""Stage 06: Automatic Hardware Backend Selection & Certified Execution (G01-G04, G07)."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from runtime.hw.contracts import Contract, satisfies
from runtime.hw.discovery import HardwareProfile, discover
from runtime.hw.dispatch import BackendRefused, Decision
from runtime.hw.registry import AVX2_SET, AVX512_SET, BASELINE_X86
from runtime.toolchain_contract import STATUS_VERIFIED, evaluate_toolchain_contract, toolchain_mode
from runtime.universal_kernel import (
    CompiledUniversalKernel,
    ComputeKernelSpec,
    compile_and_certify_kernel,
)

UNIVERSAL_PREFERENCE = ("avx512_generic", "avx2_generic", "neon_generic", "scalar_c")

_PROFILE_REQUIREMENTS: dict[str, tuple[str, frozenset[str]]] = {
    "avx512_generic": ("x86_64", AVX512_SET),
    "avx2_generic": ("x86_64", AVX2_SET),
    "neon_generic": ("aarch64", frozenset({"fp", "asimd"})),
    "scalar_c": ("any", frozenset()),
}


def _potential_contract(spec: ComputeKernelSpec, profile: str) -> Contract:
    if spec.dtype == "uint64":
        return Contract("BIT_EXACT@cross", cross_backends=frozenset({"scalar_reference", profile}))
    # INT S07-F03: static, the same derivation the certifier uses; no PROVEN claim without it
    from runtime.universal_kernel import derive_abs_bound
    eps = 1e-5 if spec.dtype == "float32" else 1e-12
    der = derive_abs_bound(spec)
    if der is None:
        return Contract("EMPIRICALLY_BOUNDED", eps_ulp=eps, reference="scalar_reference", error_kind="abs")
    want = spec.contract
    stated = want.eps_ulp if (want is not None and want.error_kind == "abs" and want.eps_ulp is not None
                              and der["bound"] <= want.eps_ulp) else der["bound"]
    if want is not None and want.mode == "EMPIRICALLY_BOUNDED" and stated > (want.eps_ulp or 0):
        return Contract("EMPIRICALLY_BOUNDED", eps_ulp=eps, reference="scalar_reference", error_kind="abs")   # C-03
    return Contract("PROVEN_BOUNDED", eps_ulp=stated, reference="scalar_reference", error_kind="abs")


def host_can_execute(profile: str, hw: HardwareProfile | None = None) -> tuple[bool, tuple[str, ...]]:
    """INT S07-F05: can THIS host (or the given profile) run code built for `profile`? ISA/arch only."""
    hw = hw if hw is not None else discover()
    if profile not in _PROFILE_REQUIREMENTS:
        return False, (f"UNKNOWN_PROFILE:{profile}",)
    req_arch, req_isa = _PROFILE_REQUIREMENTS[profile]
    reasons: list[str] = []
    if req_arch != "any" and hw.arch != req_arch:
        reasons.append(f"ARCH_MISMATCH:{req_arch}!={hw.arch}")
    if req_arch == "any" and hw.arch == "x86_64":
        req_isa = BASELINE_X86
    missing = req_isa - hw.os_enabled
    if missing:
        reasons.append("ISA_MISSING:" + ",".join(sorted(missing)))
    return not reasons, tuple(reasons)


def host_abi() -> tuple[bool, str]:
    """C-14: the universal kernels assume LP64 little-endian (size_t n passed in a 64-bit register)."""
    import ctypes
    import sys as _sys
    why = []
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        why.append(f"POINTER_{ctypes.sizeof(ctypes.c_void_p) * 8}")
    if ctypes.sizeof(ctypes.c_size_t) != 8:
        why.append(f"SIZE_T_{ctypes.sizeof(ctypes.c_size_t) * 8}")
    if _sys.byteorder != "little":
        why.append("BIG_ENDIAN")
    return not why, ";".join(why) or "LP64_LE"


def best_host_profile(hw: HardwareProfile | None = None) -> str:
    """INT S07-F05: the profile tests should expect on this machine (UNIVERSAL_PREFERENCE order)."""
    hw = hw if hw is not None else discover()
    return next(p for p in UNIVERSAL_PREFERENCE if host_can_execute(p, hw)[0])


def evaluate_profile_eligibility(
    profile: str,
    hw: HardwareProfile,
    spec: ComputeKernelSpec,
    toolchain: dict[str, Any] | None = None,
) -> Decision:
    if profile not in _PROFILE_REQUIREMENTS:
        return Decision(profile, False, (f"UNKNOWN_PROFILE:{profile}",))

    reasons: list[str] = []
    req_arch, req_isa = _PROFILE_REQUIREMENTS[profile]
    if req_arch != "any" and hw.arch != req_arch:
        reasons.append(f"ARCH_MISMATCH:{req_arch}!={hw.arch}")
    if req_arch == "x86_64" and profile == "scalar_c":
        req_isa = BASELINE_X86

    missing = req_isa - hw.os_enabled
    if missing:
        not_in_cpu = missing - hw.cpu_features
        disabled = missing & hw.cpu_features
        if not_in_cpu:
            reasons.append("ISA_MISSING:" + ",".join(sorted(not_in_cpu)))
        if disabled:
            reasons.append("OS_STATE_DISABLED:" + ",".join(sorted(disabled)))

    abi_ok, abi_why = host_abi()
    if not abi_ok:
        reasons.append(f"ABI_MISMATCH:{abi_why}")
    cand_contract = _potential_contract(spec, profile)
    ok_c, why_c = satisfies(cand_contract, spec.contract)
    if not ok_c:
        reasons.append(f"CONTRACT_MISMATCH:{why_c}")

    if toolchain is not None:
        clang_info = (toolchain.get("tools") or {}).get("clang") or {}
        if clang_info.get("status") != STATUS_VERIFIED:
            reasons.append(f"TOOLCHAIN_NOT_READY:{clang_info.get('reason', 'CLANG_MISSING')}")

    return Decision(profile, not reasons, tuple(reasons))


@dataclass
class AutoDispatchResult:
    selected_profile: str
    hardware_arch: str
    decisions: list[Decision]
    compiled: CompiledUniversalKernel | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_profile": self.selected_profile,
            "hardware_arch": self.hardware_arch,
            "decisions": [d.to_json() for d in self.decisions],
            "certified": self.compiled is not None and not self.compiled.research,   # S07-F06
            "so_sha256": self.compiled.so_sha256 if self.compiled else None,
            "isa_markers": self.compiled.isa_markers if self.compiled else [],
            "toolchain_mode": self.compiled.toolchain_mode if self.compiled else toolchain_mode(),
            "research": self.compiled.research if self.compiled else False,
        }


def select_and_build_universal_kernel(
    spec: ComputeKernelSpec,
    out_dir: Path | None = None,
    *,
    hw: HardwareProfile | None = None,
    forced: str | None = None,
    compile_binary: bool = True,
) -> AutoDispatchResult:
    profile_hw = hw if hw is not None else discover()
    tc = evaluate_toolchain_contract(mode=toolchain_mode())

    if forced is None:
        forced = os.environ.get("SUPEROPT_BACKEND") or None
    if forced is not None and forced not in _PROFILE_REQUIREMENTS:
        raise BackendRefused(f"UNKNOWN_BACKEND:{forced}")

    candidates = [forced] if forced else list(UNIVERSAL_PREFERENCE)
    decisions = [evaluate_profile_eligibility(p, profile_hw, spec, toolchain=tc) for p in candidates]

    if not any(d.eligible for d in decisions):
        if forced:
            raise BackendRefused(f"BACKEND_NOT_ELIGIBLE:{forced}:" + ";".join(decisions[0].reasons))
        raise BackendRefused("NO_ELIGIBLE_UNIVERSAL_KERNEL:SAFE_REFUSAL")
    if compile_binary and out_dir is None:
        raise ValueError("OUT_DIR_REQUIRED_WHEN_COMPILE_BINARY_TRUE")

    # C-14: an eligible profile that fails certification is recorded and the next eligible one is tried
    # (never for a forced backend); no certified kernel at all -> explicit refusal with every cause
    winner: str | None = None
    compiled: CompiledUniversalKernel | None = None
    failures: list[str] = []
    for i, d in enumerate(decisions):
        if not d.eligible:
            continue
        if not compile_binary:
            winner = d.kernel
            break
        try:
            compiled = compile_and_certify_kernel(spec, out_dir,
                                                  profile=d.kernel, hw=profile_hw)
            winner = d.kernel
            break
        except (AssertionError, ValueError, BackendRefused, RuntimeError, OSError) as e:
            cause = f"CERTIFICATION_FAILED:{type(e).__name__}:{str(e)[:200]}"
            decisions[i] = Decision(d.kernel, False, tuple(d.reasons) + (cause,))
            failures.append(f"{d.kernel}:{cause}")
            if forced:
                raise BackendRefused(f"BACKEND_NOT_CERTIFIABLE:{forced}:{cause}") from e
    if winner is None:
        raise BackendRefused("NO_CERTIFIED_UNIVERSAL_KERNEL:" + " | ".join(failures))

    return AutoDispatchResult(
        selected_profile=winner,
        hardware_arch=profile_hw.arch,
        decisions=decisions,
        compiled=compiled,
    )
