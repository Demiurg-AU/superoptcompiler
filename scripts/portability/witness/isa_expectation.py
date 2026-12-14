"""INT F16: two-axis ISA expectation, derived from the generator contract BEFORE judging the I witness.

computation_expected: YES | NO | UNKNOWN  - from element counts seen at each kernel call
isa_expectation:      REQUIRED | OPTIONAL | FORBIDDEN | UNKNOWN - from generator_contracts.json
I_EXPECTATION:        PASS (expectation met) | FAIL (REQUIRED not executed, or FORBIDDEN executed) |
                      NOT_TESTED (no contract: UNKNOWN)
The absence of useful computation is not evidence that no vector instruction ran; with NO computation only a
FORBIDDEN violation fails. The factual I witness is never changed here."""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path

CONTRACTS = json.loads((Path(__file__).resolve().parent / "generator_contracts.json").read_text())["contracts"]


def contract_for(lib: str | None) -> dict | None:
    name = os.path.basename(lib or "")
    return next((c for c in CONTRACTS if fnmatch.fnmatch(name, c["match"])), None)


def call_expectation(ev: dict) -> dict:
    el = ev.get("elements") or {}
    if el.get("written_max"):
        n, isz = el["written_max"], el.get("written_itemsize") or 1
    else:
        cands = [s for s, _ in el.get("args", [])] + list(el.get("descriptor_elements", []))
        n = max(cands) if cands else None
        isz = max((i for _, i in el.get("args", [])), default=1)
    comp = "UNKNOWN" if n is None else ("NO" if n == 0 else "YES")
    c = contract_for(ev.get("lib"))
    if c is None:
        isa = "UNKNOWN"
    elif c["vector_path"] == "SCALAR_ONLY":
        isa = "FORBIDDEN"
    elif c["vector_path"] == "MANDATORY" and comp == "YES" and n * isz >= c["vector_bytes"]:
        isa = "REQUIRED"
    elif c["vector_path"] in ("MANDATORY", "COMPILER_DEPENDENT"):
        isa = "OPTIONAL"
    else:
        isa = "UNKNOWN"
    return {"lib": os.path.basename(ev.get("lib") or ""), "elements": n, "itemsize": isz,
            "computation_expected": comp, "isa_expectation": isa, "basis": (c or {}).get("basis")}


def test_expectation(call_events: list[dict], executed: bool | None) -> dict:
    """Combine the calls of one test with the factual execution result (I witness)."""
    per = [call_expectation(e) for e in call_events if e.get("event") == "call"]
    isas = {p["isa_expectation"] for p in per}
    if not per:
        verdict, why = "NOT_TESTED", "no kernel call"
    elif "FORBIDDEN" in isas and executed:
        verdict, why = "FAIL", "vector ISA executed in a library whose contract forbids it"
    elif "REQUIRED" in isas and executed is False:
        verdict, why = "FAIL", "contract requires vector ISA for this problem size; none executed"
    elif "UNKNOWN" in isas:
        verdict, why = "NOT_TESTED", "no generator contract for a called library"
    elif executed is None:
        verdict, why = "NOT_TESTED", "execution not observed (no gdb)"
    else:
        verdict, why = "PASS", "expectation met"
    return {"I_EXPECTATION": verdict, "reason": why, "calls": per}
