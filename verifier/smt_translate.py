"""C-25: translate z3-specific operators out of a recorded query so that cvc5 can decide it.

Only two operators, each by a RELAXATION whose soundness for UNSAT is checkable:

  (fp.to_ieee_bv E)  ->  fresh bit-vector b,   constraint  (= ((_ to_fp eb sb) b) E)
  (** k e), k numeral ->  fresh p (sort of the term), constraints (=> (= e v) (= p k^v)) for v = 0..VMAX

Identical subterms map to the same fresh symbol. Every model M of the original query extends to a model of the
translation (b := to_ieee_bv^M(E), p := k^e) PROVIDED lemma L holds: forall x. to_fp(to_ieee_bv(x)) = x — checked
by `lemma_to_ieee_bv()` for the float sorts that occur (z3 bit-blasting; it is also the IEEE-754 encoding fact for
non-NaN and z3's documented NaN behaviour). For '**' the constraints are k^v by definition. Hence:

  UNSAT(translation)  =>  UNSAT(original)        (SAT of the translation is INCONCLUSIVE, never a refutation)

The result of cvc5 on a translation is labelled UNSAT_CROSS_SOLVER_VIA_TRANSLATION, never UNSAT_CROSS_SOLVER.
"""
from __future__ import annotations

import hashlib

import z3

VMAX = 64


def _is_numeral(e) -> bool:
    return z3.is_int_value(e) or z3.is_rational_value(e)


def translate(smt2: str) -> dict:
    asserts = z3.parse_smt2_string(smt2)
    memo, fresh, side, ops, sorts = {}, {}, [], [], set()

    def go(e):
        k = e.get_id()
        if k in memo:
            return memo[k]
        if z3.is_app(e):
            kids = [go(c) for c in e.children()]
            kind = e.decl().kind()
            key = None
            if kind == z3.Z3_OP_FPA_TO_IEEE_BV:
                arg = kids[0]
                key = ("bv", kids[0].sexpr())
                if key not in fresh:
                    s = arg.sort()
                    b = z3.BitVec(f"c25_ieee_{len(fresh)}", s.ebits() + s.sbits())
                    fresh[key] = b
                    side.append(z3.fpBVToFP(b, s) == arg)
                    sorts.add((s.ebits(), s.sbits()))
                    ops.append("fp.to_ieee_bv")
                r = fresh[key]
            elif kind == z3.Z3_OP_POWER and _is_numeral(kids[0]):
                base, ex = kids
                key = ("pow", base.sexpr(), ex.sexpr())
                if key not in fresh:
                    p = z3.Const(f"c25_pow_{len(fresh)}", e.sort())
                    fresh[key] = p
                    bv = base.as_long() if z3.is_int_value(base) else base.as_fraction()
                    for v in range(0, VMAX + 1):
                        val = bv ** v
                        side.append(z3.Implies(ex == v, p == (z3.IntVal(val) if e.sort() == z3.IntSort() else z3.RealVal(val))))
                    ops.append("**")
                r = fresh[key]
            elif kind in (z3.Z3_OP_FPA_TO_IEEE_BV, z3.Z3_OP_POWER):
                raise ValueError(f"UNSUPPORTED_FOR_TRANSLATION:{e.decl().name()}")
            else:
                r = e.decl()(*kids) if kids else e
        else:
            r = e
        memo[k] = r
        return r

    out = [go(a) for a in asserts]
    s = z3.Solver()
    s.add(*out, *side)
    text = s.to_smt2()
    if "fp.to_ieee_bv" in text or "(** " in text:
        raise ValueError("TRANSLATION_INCOMPLETE")
    return {"smt2": text, "operators": sorted(set(ops)), "fresh_symbols": len(fresh), "side_constraints": len(side),
            "float_sorts": sorted(sorts), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def lemma_to_ieee_bv(eb: int, sb: int, timeout_ms: int = 600000) -> str:
    """forall x. to_fp(to_ieee_bv(x)) = x, checked by z3 (negation UNSAT)."""
    S = z3.FPSort(eb, sb)
    x = z3.FP("x", S)
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(z3.fpBVToFP(z3.fpToIEEEBV(x), S) != x)
    return str(s.check())
