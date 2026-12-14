"""Kernel requirements registry (PORT-01, PORT-R03/R08/R13).

Each entry states what a *binary artifact* needs, independent of what any CPU has.
Entries that have no executable yet are kept so negative tests can exercise the
evaluator; the dispatcher never selects a non-implemented kernel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from runtime.cpu_contract import REQUIRED_FLAGS as _LEGACY_FLAGS
from runtime.hw.contracts import Contract



@dataclass(frozen=True)
class KernelSpec:
    name: str
    arch: str
    isa: frozenset[str]                       # R_K: required CPU features (os_enabled names)
    contract: Contract
    implemented: bool
    os_requirements: frozenset[str] = frozenset()   # e.g. {"amx_permission"}
    abi: str = "sysv-x86_64"
    provenance_complete: bool = True
    legacy_model: tuple[str, str, str] | None = None  # (vendor, family, model) kept per PORT-R13
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)


# -march=tigerlake enables these in GCC/Clang but the legacy flag list does not require
# them; the compiler emits them only via intrinsics/privileged code. Unproven until the
# PORT-05 instruction inventory -> part of why provenance_complete=False.
TIGERLAKE_MARCH_NOT_IN_LEGACY = frozenset({"KL", "WIDEKL", "PKU", "SGX", "SHSTK", "INVPCID"})

BASELINE_X86 = frozenset({"fpu", "cx8", "cmov", "mmx", "fxsr", "sse", "sse2"})
AVX2_SET = BASELINE_X86 | {"avx", "avx2", "fma", "bmi1", "bmi2", "f16c", "movbe", "popcnt"}
AVX512_SET = AVX2_SET | {"avx512f", "avx512dq", "avx512cd", "avx512bw", "avx512vl"}

REGISTRY: dict[str, KernelSpec] = {
    "legacy_tigerlake_native": KernelSpec(
        name="legacy_tigerlake_native", arch="x86_64",
        isa=frozenset(_LEGACY_FLAGS), contract=Contract("CONTRACT_UNRESOLVED"),
        implemented=True, provenance_complete=False,
        legacy_model=("GenuineIntel", "6", "141"),
        note="All artifacts built with -march=tigerlake (27 call sites). No inventory of emitted "
             "instructions yet -> provenance incomplete -> model restriction kept (PORT-R13). "
             "Same decision as runtime.cpu_contract.require_cpu, which stays unchanged."),
    "scalar_reference": KernelSpec(
        name="scalar_reference", arch="x86_64", isa=BASELINE_X86,
        contract=Contract("BIT_EXACT@backend"), implemented=False,
        note="PORT-04. Requirements fixed now so dispatch tests are meaningful."),
    "avx2_generic": KernelSpec(
        name="avx2_generic", arch="x86_64", isa=AVX2_SET,
        contract=Contract("BIT_EXACT@backend"), implemented=False, note="PORT-05"),
    "avx512_generic": KernelSpec(
        name="avx512_generic", arch="x86_64", isa=AVX512_SET,
        contract=Contract("BIT_EXACT@backend"), implemented=False, note="PORT-05"),
    "amx_tile": KernelSpec(
        name="amx_tile", arch="x86_64", isa=AVX512_SET | {"amx_tile", "amx_bf16"},
        contract=Contract("CONTRACT_UNRESOLVED"), implemented=False,
        os_requirements=frozenset({"amx_permission"}), note="placeholder for AMX negative tests"),
    "neon_generic": KernelSpec(
        name="neon_generic", arch="aarch64", isa=frozenset({"fp", "asimd"}),
        contract=Contract("BIT_EXACT@backend"), implemented=False, abi="aapcs64", note="PORT-09"),
}

# Preference order when no validated performance model exists (PORT-R14): fixed, deterministic.
PREFERENCE = ("amx_tile", "legacy_tigerlake_native", "avx512_generic", "avx2_generic",
              "neon_generic", "scalar_reference")
