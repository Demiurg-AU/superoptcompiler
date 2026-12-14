"""Eligible(K, H, c) and safe backend selection (PORT-01, PORT-R09/R14).

    Eligible(K,H,c) = [arch_K = arch_H] AND [R_K subset of os_enabled_H] AND O(K,H)
                      AND A(K,H) AND [contract(K) >= c] AND V(K,H,c)

Performance never influences eligibility; among eligible kernels a fixed preference
order is used until a validated performance model exists. SUPEROPT_BACKEND only
narrows the candidate set to one kernel; it cannot make an ineligible kernel run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from runtime.hw.contracts import Contract, satisfies
from runtime.hw.discovery import HardwareProfile
from runtime.hw.registry import PREFERENCE, REGISTRY, KernelSpec

_ABI = {"x86_64": "sysv-x86_64", "aarch64": "aapcs64"}


@dataclass(frozen=True)
class Decision:
    kernel: str
    eligible: bool
    reasons: tuple[str, ...]

    def to_json(self) -> dict:
        return {"kernel": self.kernel, "eligible": self.eligible, "reasons": list(self.reasons)}


def eligible(k: KernelSpec, h: HardwareProfile, c: Contract | None) -> Decision:
    why: list[str] = []
    if k.arch != h.arch:
        why.append(f"ARCH:{k.arch}!={h.arch}")
    missing = k.isa - h.os_enabled
    if missing:
        not_in_cpu = missing - h.cpu_features
        disabled = missing & h.cpu_features
        if not_in_cpu:
            why.append("ISA_MISSING:" + ",".join(sorted(not_in_cpu)))
        if disabled:
            why.append("OS_STATE_DISABLED:" + ",".join(sorted(disabled)))
    if "amx_permission" in k.os_requirements and h.amx_permission != "GRANTED":
        why.append(f"OS_PERMISSION:amx={h.amx_permission}")
    if k.abi != _ABI.get(h.arch):
        why.append(f"ABI:{k.abi}")
    if k.legacy_model is not None:
        have = (h.vendor, str(h.family), str(h.model))
        if have != k.legacy_model:
            why.append("LEGACY_MODEL_RESTRICTION:provenance_incomplete")
    ok_c, why_c = satisfies(k.contract, c)
    if not ok_c:
        why.append(f"CONTRACT:{why_c}")
    if not k.implemented:
        why.append("NOT_IMPLEMENTED")
    return Decision(k.name, not why, tuple(why))


class BackendRefused(RuntimeError):
    pass


def select(h: HardwareProfile, c: Contract | None = None, *, forced: str | None = None,
           registry: dict[str, KernelSpec] | None = None) -> tuple[str, list[Decision]]:
    reg = registry or REGISTRY
    if forced is None:
        forced = os.environ.get("SUPEROPT_BACKEND") or None
    if forced is not None and forced not in reg:
        raise BackendRefused(f"UNKNOWN_BACKEND:{forced}")
    names = [forced] if forced else [n for n in PREFERENCE if n in reg]
    decisions = [eligible(reg[n], h, c) for n in names]
    for d in decisions:
        if d.eligible:
            return d.kernel, decisions
    if forced:
        raise BackendRefused(f"BACKEND_NOT_ELIGIBLE:{forced}:" + ";".join(decisions[0].reasons))
    raise BackendRefused("NO_ELIGIBLE_KERNEL:SAFE_REFUSAL")
