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


_FRONTEND = Path(__file__).resolve().parent / "frontend_contracts.json"
FRONTEND_CONTRACTS = json.loads(_FRONTEND.read_text())["contracts"] if _FRONTEND.exists() else []   # C-07


def contract_for(lib: str | None, symbol: str | None = None) -> dict | None:
    name = os.path.basename(lib or "")
    c = next((c for c in CONTRACTS if fnmatch.fnmatch(name, c["match"])), None)
    if c is not None:
        return c
    # C-07: a frontend contract applies only to its generator's symbol (generic names such as gemm.so collide)
    return next((c for c in FRONTEND_CONTRACTS if fnmatch.fnmatch(name, c["match"]) and symbol == c["symbol"]), None)


def frontend_condition(c: dict, descriptors: list | None) -> tuple[bool | None, str]:
    """C-07: does the contract's vector condition hold for this call? None = not evaluable."""
    if c.get("vector_path") != "MANDATORY":
        return None, f"vector_path {c.get('vector_path')}"
    n_mem = len(c.get("memrefs", []))
    if not descriptors or len(descriptors) != n_mem:
        return None, f"descriptors {len(descriptors or [])} != memref args {n_mem}"
    if any(int(x) <= 0 for d in descriptors for x in d["sizes"]):
        return False, "degenerate: an axis has size 0"
    for k in c["vector_condition"]:
        sizes = descriptors[k["memref"]]["sizes"]
        if k["axis"] >= len(sizes):
            return None, f"axis {k['axis']} out of rank for {k['arg']}"
        if sizes[k["axis"]] < k["min"]:
            return False, f"{k['arg']} axis {k['axis']} = {sizes[k['axis']]} < {k['min']}"
    return True, "all vector conditions hold"


def call_expectation(ev: dict) -> dict:
    el = ev.get("elements") or {}
    if el.get("written_max"):
        n, isz = el["written_max"], el.get("written_itemsize") or 1
    else:
        cands = [s for s, _ in el.get("args", [])] + list(el.get("descriptor_elements", []))
        n = max(cands) if cands else None
        isz = max((i for _, i in el.get("args", [])), default=1)
    comp = "UNKNOWN" if n is None else ("NO" if n == 0 else "YES")
    c = contract_for(ev.get("lib"), ev.get("symbol"))
    cond = None
    if c is not None and "vector_condition" in c:                      # C-07 frontend contract
        holds, cond = frontend_condition(c, ev.get("descriptors"))
        isa = "REQUIRED" if holds else "OPTIONAL"
    elif c is None:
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
            "computation_expected": comp, "isa_expectation": isa, "basis": (c or {}).get("basis"),
            **({"condition": cond} if cond is not None else {})}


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
