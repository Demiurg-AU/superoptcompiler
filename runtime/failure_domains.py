"""INT F15/F17: one failure-domain table for the whole project.

A failure first gets a STABLE CAUSE CODE (PORT-02d preregistered rules in
evidence/portability/PORT-02d/expected-transitions.json, applied by scripts/portability/owner_gate.cause_code;
unchanged), then a DOMAIN from the table below. Pre-rules catch messages the PORT-02d rules leave unclassified.
Used by scripts/portability/owner_gate.classify_failure_domain, runtime/toolchain_contract.classify_execution_error
and scripts/portability/integration_snapshot.py."""
from __future__ import annotations

import re

CPU_CONTRACT = "CPU_CONTRACT"
ENV_MISSING = "ENV_MISSING"
TOOLCHAIN_DRIFT = "TOOLCHAIN_DRIFT"
VERIFIER_ABSTAIN = "VERIFIER_ABSTAIN"
BASELINE_DRIFT = "BASELINE_DRIFT"
COMPILER_DEFECT = "COMPILER_DEFECT"          # candidate until triaged: compiler bug OR wrong test

PRE_RULES = [  # (regex on the raw text, cause code) - checked before the PORT-02d rules
    (r"DISTRIBUTION_VERSION_MISMATCH", "TOOLCHAIN_DRIFT:DISTRIBUTION_VERSION_MISMATCH"),
    (r"TOOLCHAIN_DRIFT:([A-Z0-9_]+)", "TOOLCHAIN_DRIFT:{1}"),
    (r"ALIVE_TV_MISSING|alive-tv|alive2", "ALIVE2_MISSING"),
    (r"ENV_MISSING:([A-Z0-9_]+)", "ENV_MISSING:{1}"),
    (r"No such file or directory: '[A-Za-z0-9+._-]+-(?:22|21)'", "LLVM22_TOOL_MISSING"),
    (r"HOST_CANNOT_EXECUTE_PROFILE", "HOST_CANNOT_EXECUTE_PROFILE"),
]


def domain_of(cause: str | None) -> tuple[str, str]:
    """cause code -> (domain, public code)."""
    c = cause or ""
    if c == "CPU_CONTRACT_TIGERLAKE_ONLY" or c == "HOST_CANNOT_EXECUTE_PROFILE":
        return CPU_CONTRACT, c
    if c in ("ALIVE2_MISSING", "ENV_CHECK_FAILED:ALIVE_TV_MISSING"):
        return ENV_MISSING, "ENV_MISSING:ALIVE2_MISSING"
    if c == "LLVM22_TOOL_MISSING":
        return ENV_MISSING, "ENV_MISSING:LLVM22_TOOL_MISSING"
    if c.startswith("ENV_CHECK_FAILED:"):
        return ENV_MISSING, "ENV_MISSING:" + c.split(":", 1)[1]
    if c.startswith("ENV_MISSING:"):
        return ENV_MISSING, c
    if c.startswith("TOOLCHAIN_DRIFT"):
        return TOOLCHAIN_DRIFT, c
    if c == "VERIFIER_ABSTAIN":
        return VERIFIER_ABSTAIN, c
    if c == "BASELINE_VERIFICATION_FAILED":
        return BASELINE_DRIFT, c
    return COMPILER_DEFECT, "COMPILER_DEFECT_CANDIDATE"


def pre_cause(text: str) -> str | None:
    for rx, code in PRE_RULES:
        m = re.search(rx, text or "")
        if m:
            return code.replace("{1}", m.group(1)) if "{1}" in code and m.groups() else code
    return None
