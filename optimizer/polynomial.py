import functools
import z3

from frontend.multivar import (
    tree_cost,
    dag_cost,
    prove,
)

MOD = 1 << 32
MASK = MOD - 1

MAX_TERMS = 512
MAX_DEGREE = 16


def clean(poly, width=32):
    mask = (1 << width) - 1

    result = {
        term: coefficient & mask
        for term, coefficient in poly.items()
        if coefficient & mask
    }

    if len(result) > MAX_TERMS:
        raise ValueError("POLYNOMIAL_TERM_LIMIT")

    return result


def add(a,b,sign=1,*,width=32):

    result = dict(a)

    for term,value in b.items():

        result[term] = (
            result.get(term,0)
            + sign*value
        )

    return clean(result, width)


def multiply(a,b,*,width=32):
    mask = (1 << width) - 1

    result = {}

    for left,lc in a.items():

        for right,rc in b.items():

            term = tuple(
                sorted(left+right)
            )

            if len(term) > MAX_DEGREE:
                raise ValueError(
                    "POLYNOMIAL_DEGREE_LIMIT"
                )

            result[term] = (
                result.get(term,0)
                + lc*rc
            ) & mask

            if len(result) > MAX_TERMS:
                raise ValueError(
                    "POLYNOMIAL_TERM_LIMIT"
                )

    return clean(result, width)


@functools.lru_cache(maxsize=4096)
def polynomial(node,width=32):
    if width not in (32,64):
        raise ValueError("POLYNOMIAL_WIDTH")

    op = node[0]

    if op == "var":
        return {(node[1],):1}

    if op == "const":
        return clean({():node[1]}, width)

    if op not in ("add","sub","mul"):
        raise ValueError(
            "NOT_A_POLYNOMIAL"
        )

    a = polynomial(node[1],width)
    b = polynomial(node[2],width)

    if op == "add":
        return add(a,b,width=width)

    if op == "sub":
        return add(a,b,-1,width=width)

    return multiply(a,b,width=width)


def reconstruct(poly):

    terms = []

    for monomial,coefficient in sorted(
        poly.items()
    ):

        factors = [
            ("var",name)
            for name in monomial
        ]

        if coefficient != 1 or not factors:

            factors.insert(
                0,("const",coefficient)
            )

        term = factors[0]

        for factor in factors[1:]:

            term = ("mul",term,factor)

        terms.append(term)

    if not terms:
        return ("const",0)

    result = terms[0]

    for term in terms[1:]:

        result = ("add",result,term)

    return result


def polynomial_candidate(source, width):
    """Unproved proposal only. The caller must prove it at the exact width.

    Existing BV32 behavior is preserved; BV64 shares the same bounded
    normalizer and cache (whose key includes width).
    """
    if width not in (32, 64):
        return None
    try:
        candidate = reconstruct(polynomial(source, width))
    except ValueError:
        return None
    return candidate if dag_cost(candidate) < dag_cost(source) else None


def symbolic(node,variables):

    op = node[0]

    if op == "var":
        return variables[node[1]]

    if op == "const":
        return z3.BitVecVal(node[1],32)

    a = symbolic(node[1],variables)
    b = symbolic(node[2],variables)

    operations = {
        "add":lambda:a+b,
        "sub":lambda:a-b,
        "mul":lambda:a*b,
        "and":lambda:a&b,
        "or":lambda:a|b,
        "xor":lambda:a^b,
    }

    return operations[op]()


def prove_i32(source,target,parameters):

    variables = {
        name:z3.BitVec(name,32)
        for name in parameters
    }

    solver = z3.Solver()
    solver.set(timeout=10000)

    solver.add(
        z3.simplify(
            symbolic(source,variables)
            != symbolic(target,variables),
            som=True,
        )
    )

    result = solver.check()

    if result == z3.unsat:
        return "PASS"

    if result == z3.sat:
        return "FAIL"

    return "ABSTAIN"


def optimize_polynomial(source,parameters):

    try:

        candidate = reconstruct(
            polynomial(source)
        )

    except ValueError as exc:

        return source,{
            "verdict":"ABSTAIN",
            "reason":str(exc),
        }

    verdict = prove_i32(
        source,candidate,parameters
    )

    improved = (
        dag_cost(candidate)
        < dag_cost(source)
    )

    accepted = (
        verdict == "PASS"
        and improved
    )

    return (
        candidate if accepted else source,
        {
            "verdict":verdict,
            "accepted":accepted,
            "before":dag_cost(source),
            "after":dag_cost(
                candidate if accepted else source
            ),
        }
    )


def variables_used(node):

    if node[0] == "var":
        return {node[1]}

    if node[0] == "const":
        return set()

    return (
        variables_used(node[1])
        | variables_used(node[2])
    )
