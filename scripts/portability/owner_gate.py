"""Pure gate evaluator for the owner native check (PORT-02a).

No I/O except junit parsing; every decision is a function of the collected report, so it
can be tested with deliberately broken reports (negative controls, tests/test_port_owner_gate.py).

REQUIRED statuses (exactly these ten; OWNER_ACCEPTANCE = PASS iff all ten are PASS):
  EVIDENCE_INTEGRITY     committed SHA256SUMS of the earlier stages
  DISPATCH_AGREEMENT     legacy require_cpu() and new evaluator decide the same
  NATIVE_ELIGIBILITY     on the owner machine both must ALLOW the legacy kernel (AUD-001)
  ISA_EXECUTION          a test AVX-512 binary ran: zmm in it, exit 0, result correct
  KERNEL_EXECUTION       PORT-02d: every test preregistered as T5 has witnesses B,L,C,I,K = PASS
                         (binary hash, load, call, required-ISA instruction executed per gdb
                         single-step, knock-out makes the test fail)
  NUMERICAL_EMPIRICAL    PORT-02d: every T6 test has M,N = PASS (perturbing each written buffer
                         makes it fail; passes unmodified); level/reference/tolerance from the
                         frozen classification, never higher; empirical only, not formal
  BUILD_INDEPENDENCE     the base commit was built in its own cargo target dir
  PYTEST_RUNS            both runs ended normally (rc 0/1), junit complete, ids unique
  REGRESSION             PORT-02d cause-aware: transitions classified FIX / ERROR_FIX / REGRESSION /
                         PERSISTENT / CAUSE_CHANGE / MASKING / LOST using stable cause codes;
                         FIX only for the 31 PORT-02c ids, CAUSE_CHANGE only for 4 registered ids,
                         PERSISTENT allowed; anything else FAIL
  PREREGISTRATION        new tests == frozen id list exactly, every one PASS (SKIP = failure)
PROJECT OBLIGATIONS, not acceptance criteria of this stage (status DEFERRED with target stage;
PORT-01 preregistered that no production call site is rerouted to the new dispatcher, PORT-R13):
  DISPATCH_EXECUTION -> PORT-03/PORT-05, END_TO_END -> PORT-05
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

PYTEST_OK_RC = {0, 1}          # 1 = some tests failed; the baseline has known failures
PASS, FAIL, HOLD, NOT_TESTED = "PASS", "FAIL", "HOLD", "NOT_TESTED"
DEFERRED, PASS_SCOPED = "DEFERRED", "PASS_SCOPED"
REQUIRED = ("EVIDENCE_INTEGRITY", "DISPATCH_AGREEMENT", "NATIVE_ELIGIBILITY", "ISA_EXECUTION",
            "KERNEL_EXECUTION", "NUMERICAL_EMPIRICAL", "BUILD_INDEPENDENCE", "PYTEST_RUNS",
            "REGRESSION", "PREREGISTRATION")
INFORMATIONAL = ("DISPATCH_EXECUTION", "END_TO_END")
_DEFERRED = {"DISPATCH_EXECUTION": "PORT-03 (routing) / PORT-05 (legacy restriction lifted)",
             "END_TO_END": "PORT-05"}
_DEFERRED_WHY = "project obligation, not required in this stage: no production call site is rerouted to the new dispatcher yet (PORT-01 prereg, PORT-R13)"
LEVELS = {"N0": 0, "N1": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5}
T5_WITNESSES = ["B", "L", "C", "I", "K"]
T6_WITNESSES = ["M", "N"]


def cause_code(text: str, rules: list) -> str:
    """Stable machine cause code: first matching preregistered rule wins (PORT-02d)."""
    import re
    for rx, code in rules:
        m = re.search(rx, text or "")
        if m:
            return code.replace("{1}", m.group(1)) if "{1}" in code and m.groups() else code
    return "UNCLASSIFIED"


def classify_transition(f: str, t: str, fc: str | None, tc: str | None) -> str:
    if t == "MISSING":
        return "LOST"
    if t == "SKIP" and f != "SKIP":
        return "MASKING"
    if f in ("FAIL", "ERROR") and t == "PASS":
        return "FIX" if f == "FAIL" else "ERROR_FIX"
    if f == "PASS" and t in ("FAIL", "ERROR"):
        return "REGRESSION"
    if f == t and f in ("FAIL", "ERROR"):
        return "PERSISTENT" if fc == tc else "CAUSE_CHANGE"
    return "OTHER" if f != t else "UNCHANGED"


def _with_expectation(w: dict) -> dict:
    """INT F16: where a generator contract decides (I_EXPECTATION PASS/FAIL), it replaces the factual I for
    KERNEL_EXECUTION; without a contract (NOT_TESTED/absent) the factual I is kept - no weakening."""
    if w.get("I_EXPECTATION") in (PASS, FAIL):
        return dict(w, I=w["I_EXPECTATION"])
    return w


def _row_verdict(w: dict, required: list[str]) -> str:
    vals = [w.get(k, NOT_TESTED) for k in required]
    if any(v == FAIL for v in vals):
        return "FAILED"
    return "WITNESSED" if all(v == PASS for v in vals) else PASS_SCOPED


def _aggregate(verdicts: list[str]) -> str:
    if not verdicts:
        return NOT_TESTED
    if any(v == "FAILED" for v in verdicts):
        return FAIL
    return PASS if all(v == "WITNESSED" for v in verdicts) else PASS_SCOPED


class JunitError(ValueError):
    pass


def statuses(junit: Path, messages: dict | None = None) -> dict[str, str]:
    """testcase -> PASS/FAIL/ERROR/SKIP. Duplicate ids are an error (AUD-008), not a silent overwrite."""
    out: dict[str, str] = {}
    cases = list(ET.parse(junit).iter("testcase"))
    for tc in cases:
        st, msg = PASS, ""
        for tag, s in (("failure", "FAIL"), ("error", "ERROR"), ("skipped", "SKIP")):
            el = tc.find(tag)
            if el is not None:
                st, msg = s, (el.get("message") or "") + " " + (el.text or "")
                break
        key = f"{tc.get('classname')}::{tc.get('name')}"
        if key in out:
            raise JunitError(f"DUPLICATE_TEST_ID:{key}")
        out[key] = st
        if messages is not None:
            messages[key] = msg
    if len(out) != len(cases):
        raise JunitError("JUNIT_COUNT_MISMATCH")
    return out


def _pytest_run_ok(run: dict | None) -> tuple[bool, str]:
    if not run:
        return False, "missing"
    if run.get("rc") not in PYTEST_OK_RC:
        return False, f"rc={run.get('rc')} (2 interrupted, 3 internal, 4 usage, 5 no tests)"
    if not run.get("junit_ok"):
        return False, f"junit:{run.get('junit_error', 'missing')}"
    if run.get("n_tests", 0) <= 0:
        return False, "no tests"
    return True, "ok"


def evaluate(rep: dict, frozen_new_ids: list[str], allowed_fail_to_pass: list[str] | None = None,
             allowed_cause_change: list[str] | None = None, classification: list[dict] | None = None,
             expected_new_status: dict | None = None, renamed: list[dict] | None = None) -> dict:
    allowed = set(allowed_fail_to_pass or [])
    renamed = list(renamed or [])                  # C-13: [{"base_prefix", "new_id"}] registered renames (F14-b)
    allowed_cc = set(allowed_cause_change or [])
    g: dict[str, dict] = {}

    cs = rep.get("committed_checksums") or {}
    g["EVIDENCE_INTEGRITY"] = {"status": PASS if cs and all(cs.values()) else FAIL, "detail": cs}

    lv = rep.get("legacy_vs_new") or {}
    legacy_allows = lv.get("legacy_require_cpu") == "PASS"
    new_allows = bool((lv.get("new_evaluator") or {}).get("eligible"))
    g["DISPATCH_AGREEMENT"] = {"status": PASS if lv and legacy_allows == new_allows else FAIL,
                               "detail": {"legacy_allows": legacy_allows, "new_allows": new_allows}}
    # agreement on REFUSAL is not acceptance on the owner machine (AUD-001)
    g["NATIVE_ELIGIBILITY"] = {"status": PASS if legacy_allows and new_allows else HOLD,
                               "detail": {"legacy_allows": legacy_allows, "new_allows": new_allows}}

    ex = rep.get("execution_witness")
    if not ex:
        g["ISA_EXECUTION"] = {"status": NOT_TESTED, "detail": None}
    else:
        ok = (ex.get("zmm_refs", 0) > 0 and ex.get("rc") == 0 and ex.get("result_ok") is True
              and bool(ex.get("binary_sha256")))
        g["ISA_EXECUTION"] = {"status": PASS if ok else FAIL, "detail": ex}

    wit = rep.get("witness")
    cls = classification or []
    t5 = [r for r in cls if "T5" in r["categories"]]
    t6 = [r for r in cls if "T6" in r["categories"]]
    if not isinstance(wit, dict) or not wit.get("rows"):
        why = (wit or {}).get("why", "witness harness not run") if isinstance(wit, dict) else "witness harness not run"
        g["KERNEL_EXECUTION"] = {"status": NOT_TESTED, "detail": why}
        g["NUMERICAL_EMPIRICAL"] = {"status": NOT_TESTED, "detail": why}
    else:
        rows = wit["rows"]
        kv = {r["id"]: _row_verdict(_with_expectation((rows.get(r["id"]) or {}).get("witness", {})), T5_WITNESSES) for r in t5}
        nv = {r["id"]: _row_verdict((rows.get(r["id"]) or {}).get("witness", {}), T6_WITNESSES) for r in t6}
        g["KERNEL_EXECUTION"] = {"status": _aggregate(list(kv.values())),
                                 "detail": {"required": T5_WITNESSES, "tests": len(kv),
                                            "verdicts": {v: list(kv.values()).count(v) for v in set(kv.values())},
                                            "per_test": kv}}
        claims = rep.get("numeric_claims") or {}
        frozen = {r["id"]: (r.get("numeric") or {}) for r in t6}
        over = sorted(t for t, lv in claims.items()
                      if LEVELS.get(lv, 9) > LEVELS.get((frozen.get(t) or {}).get("level"), -1))
        st = _aggregate(list(nv.values()))
        g["NUMERICAL_EMPIRICAL"] = {"status": FAIL if over else st,
                                    "detail": {"required": T6_WITNESSES, "tests": len(nv),
                                               "verdicts": {v: list(nv.values()).count(v) for v in set(nv.values())},
                                               "unjustified_level_upgrade": over,
                                               "scope": "empirical (N0-N2) per frozen classification; no formal claim",
                                               "per_test": {t: {"verdict": v, **frozen.get(t, {})} for t, v in nv.items()}}}

    b = rep.get("engine_build")
    if b is None:
        g["BUILD_INDEPENDENCE"] = {"status": NOT_TESTED, "detail": None}
    else:
        ok = (b.get("shared_target") is False and b.get("base_rc") == 0 and bool(b.get("base_binary_sha256")))
        g["BUILD_INDEPENDENCE"] = {"status": PASS if ok else FAIL, "detail": b}

    d = rep.get("delta")
    runs_ok = [_pytest_run_ok(rep.get(k)) for k in ("pytest_branch", "pytest_base")]
    g["PYTEST_RUNS"] = {"status": PASS if all(o for o, _ in runs_ok) else FAIL,
                        "detail": [w for _, w in runs_ok]}

    if not isinstance(d, dict) or g["PYTEST_RUNS"]["status"] != PASS:
        g["REGRESSION"] = {"status": NOT_TESTED, "detail": d if not isinstance(d, dict) else "pytest runs not valid"}
        g["PREREGISTRATION"] = {"status": NOT_TESTED, "detail": None}
    else:
        trans = d.get("existing_transitions", [])
        new_st = d.get("new_tests", {})
        bad, classes = [], {}
        for t in trans:
            c = classify_transition(t.get("from"), t.get("to"), t.get("from_cause"), t.get("to_cause"))
            classes[c] = classes.get(c, 0) + 1
            ok = (c in ("FIX", "ERROR_FIX") and t.get("test") in allowed) or c == "PERSISTENT" \
                or (c == "CAUSE_CHANGE" and t.get("test") in allowed_cc)
            if c == "LOST":                        # C-13: a registered rename keeps the base status under the new id
                ok = any(str(t.get("test", "")).startswith(r["base_prefix"]) and new_st.get(r["new_id"]) == t.get("from")
                         for r in renamed)
            if not ok:
                bad.append({**t, "class": c})
        g["REGRESSION"] = {"status": PASS if not bad else FAIL,
                           "detail": {"transitions": len(trans), "classes": classes, "unregistered": bad[:20]}}
        new = d.get("new_tests", {})
        missing = sorted(set(frozen_new_ids) - set(new))
        extra = sorted(set(new) - set(frozen_new_ids))
        exp = expected_new_status or {}

        def _meets(t: str, s: str) -> bool:          # INT ACCEPT: preregistered expected status per new test
            e = exp.get(t, PASS)
            if e.startswith("ENV_DEPENDENT"):
                return True
            if e.startswith("FAIL"):
                return s in (FAIL, "ERROR")
            return s == PASS
        not_pass = sorted(t for t, s in new.items() if not _meets(t, s))
        ok = bool(frozen_new_ids) and not missing and not extra and not not_pass
        g["PREREGISTRATION"] = {"status": PASS if ok else FAIL,
                                "detail": {"expected": len(frozen_new_ids), "actual": len(new),
                                           "missing": missing[:20], "extra": extra[:20],
                                           "not_as_registered": not_pass[:20],
                                           "env_dependent": {t: new.get(t) for t in exp if exp[t].startswith("ENV_DEPENDENT")},
                                           "registered_fail": sorted(t for t in exp if exp[t].startswith("FAIL"))}}

    for k in INFORMATIONAL:
        g[k] = {"status": DEFERRED, "target_stage": _DEFERRED[k], "detail": _DEFERRED_WHY, "required": False}
    assert set(REQUIRED) | set(INFORMATIONAL) == set(g), sorted(g)
    g["OWNER_ACCEPTANCE"] = {"status": PASS if all(g[k]["status"] == PASS for k in REQUIRED) else HOLD,
                             "required": list(REQUIRED)}
    return g


def classify_failure_domain(text: str) -> dict[str, str]:
    """INT F15/F17 (COMBINE A+B): stable cause code (pre-rules, then the PORT-02d preregistered rules),
    then the single domain table in runtime/failure_domains.py."""
    import json
    from runtime.failure_domains import domain_of, pre_cause
    msg = text or ""
    if "CPU_COMPATIBILITY_HOLD" in msg:
        cause = "CPU_CONTRACT_TIGERLAKE_ONLY"
    else:
        cause = pre_cause(msg)
        if cause is None:
            rules = json.loads((Path(__file__).resolve().parents[2] / "evidence/portability/PORT-02d/expected-transitions.json")
                               .read_text())["cause_rules"]["rules"]
            cause = cause_code(msg, rules)
    domain, code = domain_of(cause)
    return {"domain": domain, "code": code, "cause": cause}
