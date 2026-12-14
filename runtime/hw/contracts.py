"""Numerical contracts and their partial order (PORT-01, PORT-R04/R14).

c_K >= c_req ("contract(K) is not weaker than the requested contract") is a partial
order, not a rank: it depends on the mode, the scope (which backends are bit-equal),
the error bound and the reference the bound is measured against.
"""
from __future__ import annotations

from dataclasses import dataclass

MODES = ("BIT_EXACT@cross", "BIT_EXACT@backend", "PROVEN_BOUNDED", "ESTIMATED_BOUNDED",
         "EMPIRICALLY_BOUNDED", "UNVERIFIED", "CONTRACT_UNRESOLVED")
# INT S07-F04: the bound's measure. 'ulp' is the PORT-01 meaning of eps_ulp (default); universal kernels
# compare absolute errors and must say so.
ERROR_KINDS = ("ulp", "abs", "rel")


@dataclass(frozen=True)
class Contract:
    mode: str
    cross_backends: frozenset[str] = frozenset()   # for BIT_EXACT@cross
    eps_ulp: float | None = None                   # for *_BOUNDED: the bound, measured in error_kind
    reference: str | None = None                   # backend the bound/equality refers to
    error_kind: str = "ulp"                        # INT S07-F04: ulp | abs | rel

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"UNKNOWN_CONTRACT_MODE:{self.mode}")
        if self.mode.endswith("BOUNDED") and (self.eps_ulp is None or self.reference is None):
            raise ValueError("BOUNDED_CONTRACT_NEEDS_EPS_AND_REFERENCE")
        if self.mode == "BIT_EXACT@cross" and len(self.cross_backends) < 2:
            raise ValueError("CROSS_CONTRACT_NEEDS_TWO_BACKENDS")
        if self.error_kind not in ERROR_KINDS:
            raise ValueError(f"UNKNOWN_ERROR_KIND:{self.error_kind}")


def satisfies(have: Contract, want: Contract | None) -> tuple[bool, str]:
    """True iff a kernel with contract `have` may serve a request for `want`."""
    if want is None or want.mode == "UNVERIFIED":
        return True, "no numerical requirement"
    if have.mode == "CONTRACT_UNRESOLVED":
        return False, "kernel contract unresolved"
    if want.mode == "CONTRACT_UNRESOLVED":
        return False, "request contract unresolved"
    if want.mode == "BIT_EXACT@cross":
        ok = have.mode == "BIT_EXACT@cross" and want.cross_backends <= have.cross_backends
        return ok, "needs bit-equality across " + ",".join(sorted(want.cross_backends))
    if want.mode == "BIT_EXACT@backend":
        return have.mode in ("BIT_EXACT@cross", "BIT_EXACT@backend"), "needs bit-exact on own backend"
    # bounded requests: error vs. want.reference must be <= want.eps_ulp
    if have.mode == "BIT_EXACT@cross" and want.reference in have.cross_backends:
        return True, "bit-equal to the reference"
    if have.mode == "BIT_EXACT@backend":
        return False, "bit-exact on own backend says nothing about distance to the reference"
    order = {"PROVEN_BOUNDED": 3, "ESTIMATED_BOUNDED": 2, "EMPIRICALLY_BOUNDED": 1}
    if have.mode not in order:
        return False, f"{have.mode} cannot serve {want.mode}"
    if order[have.mode] < order[want.mode]:
        return False, ("an estimate does not satisfy a proven-bound request" if have.mode == "ESTIMATED_BOUNDED"
                       else "an empirical bound does not satisfy an estimated or proven request")
    if have.reference != want.reference:
        return False, "bound measured against a different reference"
    if have.error_kind != want.error_kind and have.eps_ulp != 0:
        return False, f"bound in {have.error_kind}, request in {want.error_kind}"
    ok = have.eps_ulp is not None and have.eps_ulp <= want.eps_ulp
    return ok, f"eps {have.eps_ulp} <= {want.eps_ulp}" if ok else "bound too loose"
