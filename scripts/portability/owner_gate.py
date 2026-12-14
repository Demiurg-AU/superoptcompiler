"""Pure gate evaluator for the owner native check (PORT-02a).

No I/O except junit parsing; every decision is a function of the collected report, so it
can be tested with deliberately broken reports (negative controls, tests/test_port_owner_gate.py).

REQUIRED statuses (exactly these ten; OWNER_ACCEPTANCE = PASS iff all ten are PASS):
  EVIDENCE_INTEGRITY     committed SHA256SUMS of the earlier stages
  DISPATCH_AGREEMENT     legacy require_cpu() and new evaluator decide the same
  NATIVE_ELIGIBILITY     on the owner machine both must ALLOW the legacy kernel (AUD-001)
  ISA_EXECUTION          a test AVX-512 binary ran: zmm in it, exit 0, result correct
  KERNEL_EXECUTION       the 71 production AVX-512 tests of the PORT-00 baseline are no longer
                         held by the CPU contract, and at least one PASSes
  NUMERICAL_CORRECTNESS  all 71 PASS (each compiles a real compiler kernel, runs it via ctypes
                         and asserts array equality against a reference)
  BUILD_INDEPENDENCE     the base commit was built in its own cargo target dir
  PYTEST_RUNS            both runs ended normally (rc 0/1), junit complete, ids unique
  REGRESSION             every transition of an existing test is a preregistered FAIL/ERROR->PASS
                         (PORT-02c: 31 ids, environment-dependent: they flip only where z3 is not
                         at /usr/bin/z3); any other transition, incl. PASS->FAIL, is FAIL
  PREREGISTRATION        new tests == frozen id list exactly, every one PASS (SKIP = failure)
INFORMATIONAL, excluded from acceptance (NOT_APPLICABLE until PORT-03/05, because PORT-01
preregistered that no production call site is rerouted to the new dispatcher, PORT-R13):
  DISPATCH_EXECUTION, END_TO_END
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

PYTEST_OK_RC = {0, 1}          # 1 = some tests failed; the baseline has known failures
PASS, FAIL, HOLD, NOT_TESTED = "PASS", "FAIL", "HOLD", "NOT_TESTED"
NOT_APPLICABLE = "NOT_APPLICABLE"
REQUIRED = ("EVIDENCE_INTEGRITY", "DISPATCH_AGREEMENT", "NATIVE_ELIGIBILITY", "ISA_EXECUTION",
            "KERNEL_EXECUTION", "NUMERICAL_CORRECTNESS", "BUILD_INDEPENDENCE", "PYTEST_RUNS",
            "REGRESSION", "PREREGISTRATION")
INFORMATIONAL = ("DISPATCH_EXECUTION", "END_TO_END")
_NA_WHY = "PORT-01 preregistered: no production call site rerouted to the new dispatcher (PORT-R13); due PORT-03/05"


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


def evaluate(rep: dict, frozen_new_ids: list[str], allowed_fail_to_pass: list[str] | None = None) -> dict:
    allowed = set(allowed_fail_to_pass or [])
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

    pk = rep.get("production_kernels")
    if not pk or not pk.get("registered"):
        g["KERNEL_EXECUTION"] = {"status": NOT_TESTED, "detail": pk}
        g["NUMERICAL_CORRECTNESS"] = {"status": NOT_TESTED, "detail": pk}
    else:
        n = pk["registered"]
        n_pass, held = pk.get("pass", 0), pk.get("still_held", n)
        summ = {k: pk.get(k) for k in ("registered", "pass", "still_held", "missing", "other")}
        g["KERNEL_EXECUTION"] = {"status": PASS if held == 0 and n_pass > 0 else HOLD, "detail": summ}
        g["NUMERICAL_CORRECTNESS"] = {"status": PASS if n_pass == n else HOLD, "detail": summ}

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
        bad = [t for t in trans if not (t.get("test") in allowed and t.get("from") in ("FAIL", "ERROR")
                                        and t.get("to") == "PASS")]
        g["REGRESSION"] = {"status": PASS if not bad else FAIL,
                           "detail": {"transitions": len(trans), "registered_fail_to_pass": len(trans) - len(bad),
                                      "unregistered": bad[:20]}}
        new = d.get("new_tests", {})
        missing = sorted(set(frozen_new_ids) - set(new))
        extra = sorted(set(new) - set(frozen_new_ids))
        not_pass = sorted(t for t, s in new.items() if s != PASS)
        ok = bool(frozen_new_ids) and not missing and not extra and not not_pass
        g["PREREGISTRATION"] = {"status": PASS if ok else FAIL,
                                "detail": {"expected": len(frozen_new_ids), "actual": len(new),
                                           "missing": missing[:20], "extra": extra[:20],
                                           "not_pass": not_pass[:20]}}

    for k in INFORMATIONAL:
        g[k] = {"status": NOT_APPLICABLE, "detail": _NA_WHY, "required": False}
    assert set(REQUIRED) | set(INFORMATIONAL) == set(g), sorted(g)
    g["OWNER_ACCEPTANCE"] = {"status": PASS if all(g[k]["status"] == PASS for k in REQUIRED) else HOLD,
                             "required": list(REQUIRED)}
    return g
