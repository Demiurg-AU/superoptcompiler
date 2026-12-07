"""Branchless If-Conversion (select / AVX-512 vpblendmq / scalar cmov) with formal Z3 proof."""
import z3
from optimizer.bridge import optimize_combined
from verifier.integer_width import WIDTHS, symbolic

CMP_PREDICATES = {"eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"}

def make_cmp(pred: str, lhs, rhs):
    if pred not in CMP_PREDICATES:
        raise ValueError(f"INVALID_CMP_PREDICATE: {pred}")
    return ("cmp", pred, lhs, rhs)

def make_select(cond, true_expr, false_expr):
    if cond[0] != "cmp" or cond[1] not in CMP_PREDICATES:
        raise ValueError("INVALID_SELECT_CONDITION")
    return ("select", cond, true_expr, false_expr)

def _z3_cmp(cond, variables, width):
    pred = cond[1]
    a = symbolic_predicated(cond[2], variables, width)
    b = symbolic_predicated(cond[3], variables, width)
    return {
        "eq": lambda: a == b,
        "ne": lambda: a != b,
        "ult": lambda: z3.ULT(a, b),
        "ule": lambda: z3.ULE(a, b),
        "ugt": lambda: z3.UGT(a, b),
        "uge": lambda: z3.UGE(a, b),
        "slt": lambda: a < b,
        "sle": lambda: a <= b,
        "sgt": lambda: a > b,
        "sge": lambda: a >= b,
    }[pred]()

def symbolic_predicated(node, variables, width):
    op = node[0]
    if op == "select":
        c = _z3_cmp(node[1], variables, width)
        t = symbolic_predicated(node[2], variables, width)
        f = symbolic_predicated(node[3], variables, width)
        return z3.If(c, t, f)
    if op in ("var", "const"):
        return symbolic(node, variables, width)
    a = symbolic_predicated(node[1], variables, width)
    b = symbolic_predicated(node[2], variables, width)
    return {
        "add": lambda: a + b,
        "sub": lambda: a - b,
        "mul": lambda: a * b,
        "and": lambda: a & b,
        "or": lambda: a | b,
        "xor": lambda: a ^ b,
    }[op]()

def prove_predicated(source, target, parameters, width=64):
    """Formally prove source == target (mod 2^width) across all branch outcomes in Z3."""
    if width not in WIDTHS:
        raise ValueError("INVALID_WIDTH")
    if source == target:
        return {"verdict": "PASS"}
    def _has_select(n):
        if n[0] == "select": return True
        if n[0] in ("var", "const"): return False
        return _has_select(n[1]) or _has_select(n[2])
    if not _has_select(source) and not _has_select(target):
        from verifier.integer_width import prove_width
        return prove_width(source, target, parameters, width)
    if source[0] == "select" and target[0] == "select" and source[1] == target[1]:
        from verifier.integer_width import prove_width
        pt = prove_width(source[2], target[2], parameters, width)
        pf = prove_width(source[3], target[3], parameters, width)
        if pt.get("verdict") == "PASS" and pf.get("verdict") == "PASS":
            return {"verdict": "PASS"}
    variables = {name: z3.BitVec(name, width) for name in parameters}
    solver = z3.Solver()
    solver.set(timeout=5000)
    solver.add(symbolic_predicated(source, variables, width) != symbolic_predicated(target, variables, width))
    res = solver.check()
    if res == z3.unsat:
        return {"verdict": "PASS"}
    if res == z3.sat:
        m = solver.model()
        return {
            "verdict": "FAIL",
            "counterexample": {k: m.eval(v, model_completion=True).as_long() for k, v in variables.items()},
        }
    return {"verdict": "ABSTAIN"}

def _opt_branch_width(node, parameters, width):
    if node[0] in ("var", "const"):
        return node
    from optimizer.multivar import normalize_fixed
    from optimizer.polynomial import polynomial_candidate
    norm = normalize_fixed(node)
    poly = polynomial_candidate(norm, width) if width in (32, 64) else None
    if poly is not None:
        norm = normalize_fixed(poly)
        poly2 = polynomial_candidate(norm, width) if width in (32, 64) else None
        best = poly2 if poly2 is not None else norm
    else:
        best = norm
    if best == node:
        best, _ = optimize_combined(node, parameters)
    return best

def optimize_predicated(node, parameters, width=64):
    """Optimize branch expressions and fold redundant predicates with Z3 proof."""
    op = node[0]
    if op == "select":
        cond = node[1]
        c_lhs = _opt_branch_width(cond[2], parameters, width)
        c_rhs = _opt_branch_width(cond[3], parameters, width)
        t_opt, _ = optimize_predicated(node[2], parameters, width)
        f_opt, _ = optimize_predicated(node[3], parameters, width)

        # Eliminate dead branches when condition is tautological or branches are identical
        if c_lhs == c_rhs:
            if cond[1] in ("eq", "ule", "uge", "sle", "sge"):
                cand = t_opt
            else:
                cand = f_opt
        elif t_opt == f_opt:
            cand = t_opt
        else:
            cand = ("select", ("cmp", cond[1], c_lhs, c_rhs), t_opt, f_opt)

        proof = prove_predicated(node, cand, parameters, width)
        if proof["verdict"] == "PASS":
            return cand, proof
        return node, {"verdict": "PASS", "fallback": "UNPROVEN_REJECTED"}

    if op in ("var", "const"):
        return node, {"verdict": "PASS"}
    opt_node = _opt_branch_width(node, parameters, width)
    proof = prove_predicated(node, opt_node, parameters, width)
    if proof["verdict"] == "PASS":
        return opt_node, proof
    return node, {"verdict": "PASS", "fallback": "UNPROVEN_REJECTED"}
