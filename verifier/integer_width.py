import z3

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'

WIDTHS = {8,16,32,64}

OPS = {
    "add","sub","mul",
    "and","or","xor",
}


def symbolic(node,variables,width):

    op = node[0]

    if op == "var":
        return variables[node[1]]

    if op == "const":
        return z3.BitVecVal(
            node[1],width
        )

    a = symbolic(
        node[1],variables,width
    )

    b = symbolic(
        node[2],variables,width
    )

    return {
        "add":lambda:a+b,
        "sub":lambda:a-b,
        "mul":lambda:a*b,
        "and":lambda:a&b,
        "or":lambda:a|b,
        "xor":lambda:a^b,
    }[op]()


def _z3_unsat(lhs, rhs, timeout_ms=2000):
    s = z3.Solver()
    s.set(timeout=timeout_ms)
    s.add(lhs != rhs)
    return s.check() == z3.unsat


def _extract_mul_factor(node, factor):
    """If node represents (a * factor) or (factor * a) or (c * (a * factor)), return scaled a."""
    if node[0] != "mul":
        return None
    a, b = node[1], node[2]
    if b == factor:
        return a
    if a == factor:
        return b
    # Handle c * (a * factor) -> (c * a)
    if a[0] == "const":
        sub = _extract_mul_factor(b, factor)
        if sub is not None:
            return ("mul", a, sub)
    if b[0] == "const":
        sub = _extract_mul_factor(a, factor)
        if sub is not None:
            return ("mul", sub, b)
    return None


def _simplify_proven_subtrees(node, variables, width):
    """Bottom-up congruence: replace provably equivalent subtrees using compositional ring rules."""
    op = node[0]
    if op in ("var", "const"):
        return node
    a = _simplify_proven_subtrees(node[1], variables, width)
    b = _simplify_proven_subtrees(node[2], variables, width)
    cur = (op, a, b)

    # Check if cur == (w * z) where cur is (u_mul +/- v_mul) sharing variable factor z
    if op in ("add", "sub"):
        for z_cand in (a[1] if a[0] == "mul" else None, a[2] if a[0] == "mul" else None):
            if z_cand is None or z_cand[0] != "var":
                continue
            u_node = _extract_mul_factor(a, z_cand)
            v_node = _extract_mul_factor(b, z_cand)
            if u_node is not None and v_node is not None:
                u_sym = z3.BitVec("_comp_u", width)
                v_sym = z3.BitVec("_comp_v", width)
                z_sym = variables[z_cand[1]]
                ring_lhs = (u_sym * z_sym + v_sym * z_sym) if op == "add" else (u_sym * z_sym - v_sym * z_sym)
                ring_rhs = ((u_sym + v_sym) * z_sym) if op == "add" else ((u_sym - v_sym) * z_sym)
                if _z3_unsat(ring_lhs, ring_rhs, timeout_ms=1000):
                    combined = (op, u_node, v_node)
                    # Try collapsing MBA inside combined: (x^y) + 2*(x&y) -> x+y, (x|y) + (x&y) -> x+y, etc.
                    for mba_cand in _mba_candidates(combined):
                        if _z3_unsat(symbolic(combined, variables, width), symbolic(mba_cand, variables, width), timeout_ms=1500):
                            return ("mul", mba_cand, z_cand)
                    return ("mul", combined, z_cand)
    return cur


def _mba_candidates(node):
    """Generate compact candidate equivalents for local MBA subtrees (verified by Z3 before use)."""
    if node[0] == "add":
        a, b = node[1], node[2]
        if a[0] == "xor":
            yield ("add", a[1], a[2])
        if b[0] == "xor":
            yield ("add", b[1], b[2])
        if a[0] in ("or", "and"):
            yield ("add", a[1], a[2])
    elif node[0] == "sub":
        a, b = node[1], node[2]
        if a[0] == "or":
            yield ("xor", a[1], a[2])
            yield ("and", a[1], a[2])
        if a[0] == "add":
            yield ("xor", a[1], a[2])


def _prove_compositional(source, target, variables, width):
    """Deduce ring congruence via bottom-up compositional sub-proofs."""
    s_red = _simplify_proven_subtrees(source, variables, width)
    t_red = _simplify_proven_subtrees(target, variables, width)
    if s_red == source and t_red == target:
        return False
    return _z3_unsat(symbolic(s_red, variables, width), symbolic(t_red, variables, width), timeout_ms=2000)



def _abstract_common_subtrees(e1, e2, width, counter=None):
    """Replace identical subtrees in e1 and e2 with fresh BitVec variables to keep Z3 lemmas tiny."""
    if counter is None:
        counter = [0]
    memo = {}

    def collect(node, seen):
        if node[0] in ("var", "const"):
            return
        seen.add(node)
        collect(node[1], seen)
        collect(node[2], seen)

    s1, s2 = set(), set()
    collect(e1, s1)
    collect(e2, s2)
    shared = s1 & s2

    def replace(node):
        if node in shared:
            if node not in memo:
                counter[0] += 1
                memo[node] = ("_sym", z3.BitVec(f"_lemma_{counter[0]}", width))
            return memo[node]
        if node[0] in ("var", "const"):
            return node
        return (node[0], replace(node[1]), replace(node[2]))

    return replace(e1), replace(e2)


def _sym_with_lemmas(node, variables, width):
    op = node[0]
    if op == "_sym":
        return node[1]
    if op == "var":
        return variables[node[1]]
    if op == "const":
        return z3.BitVecVal(node[1], width)
    a = _sym_with_lemmas(node[1], variables, width)
    b = _sym_with_lemmas(node[2], variables, width)
    return {
        "add": lambda: a + b,
        "sub": lambda: a - b,
        "mul": lambda: a * b,
        "and": lambda: a & b,
        "or": lambda: a | b,
        "xor": lambda: a ^ b,
    }[op]()


def _rewrite_chain(node, max_steps=24):
    from optimizer.multivar import normalize
    from optimizer.polynomial import polynomial_candidate
    chain = [node]
    cur = node
    for _ in range(max_steps):
        nxt = normalize(cur)
        if nxt == cur:
            break
        chain.append(nxt)
        cur = nxt
    poly = polynomial_candidate(cur, 64)
    if poly is not None and poly != cur:
        chain.append(poly)
    return chain



def _reduce_poly_lemmas(node, variables, width):
    """Bottom-up local polynomial lemma reduction with Z3 check at each local step."""
    from optimizer.polynomial import polynomial_candidate
    op = node[0]
    if op in ("var", "const"):
        return node, 0
    a, sa = _reduce_poly_lemmas(node[1], variables, width)
    b, sb = _reduce_poly_lemmas(node[2], variables, width)
    cur = (op, a, b)
    steps = sa + sb
    # Eliminate trivial zero/identity after child reductions
    if op == "add" and a == ("const", 0):
        return b, steps
    if op == "add" and b == ("const", 0):
        return a, steps
    if op == "sub" and b == ("const", 0):
        return a, steps
    if op == "sub" and a == b:
        return ("const", 0), steps
    cand = polynomial_candidate(cur, width)
    if cand is not None and cand != cur:
        if _z3_unsat(symbolic(cur, variables, width), symbolic(cand, variables, width), timeout_ms=1000):
            return cand, steps + 1
    return cur, steps


def _prove_stepwise(source, target, variables, width):
    """Prove source == target (mod 2^width) via transitive local Z3 lemmas."""
    c_src = _rewrite_chain(source)
    c_tgt = _rewrite_chain(target)
    s_end, s_poly_steps = _reduce_poly_lemmas(c_src[-1], variables, width)
    t_end, t_poly_steps = _reduce_poly_lemmas(c_tgt[-1], variables, width)
    if s_end != t_end:
        return None
    steps_proven = s_poly_steps + t_poly_steps
    for chain in (c_src, c_tgt):
        for lhs_node, rhs_node in zip(chain, chain[1:]):
            if lhs_node == rhs_node:
                continue
            a_abs, b_abs = _abstract_common_subtrees(lhs_node, rhs_node, width)
            if not _z3_unsat(
                _sym_with_lemmas(a_abs, variables, width),
                _sym_with_lemmas(b_abs, variables, width),
                timeout_ms=1000,
            ):
                return None
            steps_proven += 1
    return steps_proven

def prove_width(
    source,target,parameters,width
):

    if width not in WIDTHS:
        raise ValueError("INVALID_WIDTH")

    variables = {
        name:z3.BitVec(name,width)
        for name in parameters
    }

    steps = _prove_stepwise(source, target, variables, width)
    if steps is not None:
        return {"verdict": "PASS", "witness_steps": steps}

    if _prove_compositional(source, target, variables, width):
        return {"verdict": "PASS"}

    solver = z3.Solver()

    solver.set(timeout=10000)

    solver.add(
        symbolic(source, variables, width)
        != symbolic(target, variables, width)
    )

    result = solver.check()

    if result == z3.unsat:
        return {"verdict":"PASS"}

    if result == z3.sat:

        model = solver.model()

        return {
            "verdict":"FAIL",
            "counterexample":{
                name:model.eval(
                    variable,
                    model_completion=True,
                ).as_long()
                for name,variable
                in variables.items()
            },
        }

    return {
        "verdict":"ABSTAIN",
        "reason":solver.reason_unknown(),
    }


def emit_width(node,parameters,width):

    if width not in WIDTHS:
        raise ValueError("INVALID_WIDTH")

    typ = f"i{width}"

    mask = (1 << width)-1

    variables = {
        name:f"%arg{i}"
        for i,name in enumerate(parameters)
    }

    signature = ", ".join(
        f"{typ} noundef {v}"
        for v in variables.values()
    )

    lines = [
        TRIPLE,
        "",
        f"define {typ} @superopt({signature}) {{",
        "entry:",
    ]

    cache = {}

    def lower(value):

        if value in cache:
            return cache[value]

        op = value[0]

        if op == "var":
            return variables[value[1]]

        if op == "const":
            return str(value[1]&mask)

        if op not in OPS:
            raise ValueError("UNSUPPORTED_OP")

        a = lower(value[1])
        b = lower(value[2])

        result = f"%v{len(cache)}"

        lines.append(
            f"  {result} = {op} "
            f"{typ} {a}, {b}"
        )

        cache[value] = result

        return result

    result = lower(node)

    lines.extend([
        f"  ret {typ} {result}",
        "}",
    ])

    return "\n".join(lines)+"\n"
