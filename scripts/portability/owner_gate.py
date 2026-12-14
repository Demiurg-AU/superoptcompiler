"""Pure gate evaluator for the owner native check (PORT-02a).

No I/O except junit parsing; every decision is a function of the collected report, so it
can be tested with deliberately broken reports (negative controls, tests/test_port_owner_gate.py).

Separate statuses instead of one boolean (external audit AUD-001):
  EVIDENCE_INTEGRITY   committed SHA256SUMS of the earlier stages
  DISPATCH_AGREEMENT   legacy require_cpu() and new evaluator decide the same
  NATIVE_ELIGIBILITY   on the owner machine both must ALLOW the legacy kernel
  NATIVE_EXECUTION     an AVX-512 kernel really ran: zmm in the binary, exit 0, result correct
  PYTEST_RUNS          both runs ended normally (rc 0/1), junit complete, ids unique
  REGRESSION           0 transitions on existing tests (registered list is empty)
  PREREGISTRATION      new tests == frozen id list exactly, every one PASS (SKIP = failure)
OWNER_ACCEPTANCE is PASS only if every one of them is PASS.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

PYTEST_OK_RC = {0, 1}          # 1 = some tests failed; the baseline has known failures
PASS, FAIL, HOLD, NOT_TESTED = "PASS", "FAIL", "HOLD", "NOT_TESTED"


class JunitError(ValueError):
    pass


def statuses(junit: Path) -> dict[str, str]:
    """testcase -> PASS/FAIL/ERROR/SKIP. Duplicate ids are an error (AUD-008), not a silent overwrite."""
    out: dict[str, str] = {}
    cases = list(ET.parse(junit).iter("testcase"))
    for tc in cases:
        st = PASS
        for tag, s in (("failure", "FAIL"), ("error", "ERROR"), ("skipped", "SKIP")):
            if tc.find(tag) is not None:
                st = s
                break
        key = f"{tc.get('classname')}::{tc.get('name')}"
        if key in out:
            raise JunitError(f"DUPLICATE_TEST_ID:{key}")
        out[key] = st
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


def evaluate(rep: dict, frozen_new_ids: list[str], registered_transitions: list | None = None) -> dict:
    registered_transitions = registered_transitions or []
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
        g["NATIVE_EXECUTION"] = {"status": NOT_TESTED, "detail": None}
    else:
        ok = (ex.get("zmm_refs", 0) > 0 and ex.get("rc") == 0 and ex.get("result_ok") is True
              and bool(ex.get("binary_sha256")))
        g["NATIVE_EXECUTION"] = {"status": PASS if ok else FAIL, "detail": ex}

    d = rep.get("delta")
    runs_ok = [_pytest_run_ok(rep.get(k)) for k in ("pytest_branch", "pytest_base")]
    g["PYTEST_RUNS"] = {"status": PASS if all(o for o, _ in runs_ok) else FAIL,
                        "detail": [w for _, w in runs_ok]}

    if not isinstance(d, dict) or g["PYTEST_RUNS"]["status"] != PASS:
        g["REGRESSION"] = {"status": NOT_TESTED, "detail": d if not isinstance(d, dict) else "pytest runs not valid"}
        g["PREREGISTRATION"] = {"status": NOT_TESTED, "detail": None}
    else:
        trans = d.get("existing_transitions", [])
        g["REGRESSION"] = {"status": PASS if trans == registered_transitions else FAIL,
                           "detail": {"transitions": len(trans)}}
        new = d.get("new_tests", {})
        missing = sorted(set(frozen_new_ids) - set(new))
        extra = sorted(set(new) - set(frozen_new_ids))
        not_pass = sorted(t for t, s in new.items() if s != PASS)
        ok = bool(frozen_new_ids) and not missing and not extra and not not_pass
        g["PREREGISTRATION"] = {"status": PASS if ok else FAIL,
                                "detail": {"expected": len(frozen_new_ids), "actual": len(new),
                                           "missing": missing[:20], "extra": extra[:20],
                                           "not_pass": not_pass[:20]}}

    g["OWNER_ACCEPTANCE"] = {"status": PASS if all(v["status"] == PASS for v in g.values()) else HOLD}
    return g
