import pathlib
import subprocess
import re

from frontend.multivar import (
    constant,
    OPERATORS,
    COMMUTATIVE,
    tree_cost,
    dag_cost,
    prove,
)

ROOT = pathlib.Path(
    __file__
).resolve().parents[1]

ENGINE = (
    ROOT/"engine/egraph/target/release/"
    "superopt-egraph"
)

SYMBOLS = {
    "add":"+",
    "sub":"-",
    "mul":"*",
    "and":"&",
    "or":"|",
    "xor":"^",
}

OPS = {
    symbol:op
    for op,symbol in SYMBOLS.items()
}


def encode(node):

    if node[0] == "var":
        return node[1]

    if node[0] == "const":
        return str(node[1])

    return (
        f"({SYMBOLS[node[0]]} "
        f"{encode(node[1])} "
        f"{encode(node[2])})"
    )


def decode(text,parameters):

    tokens = iter(
        re.findall(
            r"\(|\)|[^\s()]+",
            text,
        )
    )

    def read():

        token = next(tokens)

        if token == "(":

            op = OPS[next(tokens)]

            a = read()
            b = read()

            if next(tokens) != ")":
                raise ValueError(
                    "INVALID_EGRAPH_RESULT"
                )

            return (op,a,b)

        if token in parameters:
            return ("var",token)

        if token.isdigit():
            return constant(int(token))

        raise ValueError(
            "INVALID_EGRAPH_TOKEN"
        )

    node = read()

    if next(tokens,None) is not None:
        raise ValueError(
            "TRAILING_EGRAPH_TOKENS"
        )

    return node


def run_egraph(source,parameters):

    result = subprocess.run(
        [str(ENGINE),encode(source)],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )

    candidate = decode(
        result.stdout.strip(),
        parameters,
    )

    return candidate,result.stderr.strip()


def normalize(node):

    op = node[0]

    if op in ("var","const"):
        return node

    a = normalize(node[1])
    b = normalize(node[2])

    if op in COMMUTATIVE and a > b:
        a,b = b,a

    if a[0] == b[0] == "const":

        return constant(
            OPERATORS[op](a[1],b[1])
        )

    zero = constant(0)
    one = constant(1)

    if op in ("add","or","xor"):

        if a == zero:
            return b

        if b == zero:
            return a

    if op == "sub":

        if b == zero:
            return a

        if a == b:
            return zero

    if op == "mul":

        if zero in (a,b):
            return zero

        if a == one:
            return b

        if b == one:
            return a

    if op == "and" and zero in (a,b):
        return zero

    if op in ("and","or") and a == b:
        return a

    if op == "xor" and a == b:
        return zero

    if op == "add":

        # (x | y) + (x & y) = x + y

        if {a[0],b[0]} == {"and","or"}:

            if a[1:] == b[1:]:

                return (
                    "add",a[1],a[2]
                )

        # (x ^ y) + 2*(x & y) = x + y

        for xor_node,mul_node in [(a,b),(b,a)]:

            if (
                xor_node[0] == "xor"
                and mul_node[0] == "mul"
            ):

                for factor,and_node in [
                    mul_node[1:],
                    mul_node[1:][::-1],
                ]:

                    if (
                        factor == constant(2)
                        and and_node[0] == "and"
                        and xor_node[1:] == and_node[1:]
                    ):

                        return (
                            "add",
                            xor_node[1],
                            xor_node[2],
                        )

    if op == "sub":

        # (x | y) - (x & y) = x ^ y

        if (
            a[0] == "or"
            and b[0] == "and"
            and a[1:] == b[1:]
        ):

            return (
                "xor",a[1],a[2]
            )

    if op in ("add","sub"):

        # Normalize 2 * (a * z) -> (2 * a) * z so common factor z is exposed for MBA folding
        def lift_const_mul(n):
            if n[0] == "mul":
                m1, m2 = n[1], n[2]
                if m1[0] == "const" and m2[0] == "mul":
                    return ("mul", ("mul", m1, m2[1]), m2[2])
                if m2[0] == "const" and m1[0] == "mul":
                    return ("mul", ("mul", m2, m1[1]), m1[2])
            return n

        a_l = lift_const_mul(a)
        b_l = lift_const_mul(b)

        # x*y +/- x*z = x*(y +/- z)

        if a_l[0] == b_l[0] == "mul":

            for common,left in [
                a_l[1:],
                a_l[1:][::-1],
            ]:

                for other,right in [
                    b_l[1:],
                    b_l[1:][::-1],
                ]:

                    if common == other:

                        return (
                            "mul",
                            common,
                            (op,left,right),
                        )

    # Exact MBA identities for fixpoint collapse of deeply nested boolean-arithmetic chains
    if op == "xor":
        if a == ("const", 0): return b
        if b == ("const", 0): return a
        # (x ^ y) ^ (x | y) -> x & y
        for lhs, rhs in ((a, b), (b, a)):
            if lhs[0] == "xor" and rhs[0] == "or":
                if {lhs[1], lhs[2]} == {rhs[1], rhs[2]}:
                    return ("and", lhs[1], lhs[2])
    if op == "and":
        if a == b: return a
        if a == ("const", 0) or b == ("const", 0): return ("const", 0)
    if op == "or":
        if a == b: return a
        if a == ("const", 0): return b
        if b == ("const", 0): return a
    if op == "mul" and a[0] == "const" and b[0] == "mul":
        if b[2][0] == "var":
            return normalize(("mul", normalize(("mul", a, b[1])), b[2]))
        if b[1][0] == "var":
            return normalize(("mul", b[1], normalize(("mul", a, b[2]))))
    if op == "add" and a[0] == "mul" and b[0] == "mul":
        # Factor out common right/left multiplier (u * z) + (v * z) -> (u + v) * z so inner MBA collapses
        if a[2] == b[2]:
            return normalize(("mul", normalize(("add", a[1], b[1])), a[2]))
        if a[1] == b[1]:
            return normalize(("mul", a[1], normalize(("add", a[2], b[2]))))
    if op == "sub" and a[0] == "mul" and b[0] == "mul":
        if a[2] == b[2]:
            return normalize(("mul", normalize(("sub", a[1], b[1])), a[2]))
        if a[1] == b[1]:
            return normalize(("mul", a[1], normalize(("sub", a[2], b[2]))))
    if op == "add":
        # (x ^ y) + 2*(x & y) -> x + y
        for lhs, rhs in ((a, b), (b, a)):
            if lhs[0] == "xor" and rhs[0] == "mul":
                for c_op, and_op in ((rhs[1], rhs[2]), (rhs[2], rhs[1])):
                    if c_op == ("const", 2) and and_op[0] == "and":
                        if {lhs[1], lhs[2]} == {and_op[1], and_op[2]}:
                            return normalize(("add", lhs[1], lhs[2]))
    if op == "sub":
        # (x + y) - 2*(x & y) -> x ^ y
        if a[0] == "add" and b[0] == "mul":
            for c_op, and_op in ((b[1], b[2]), (b[2], b[1])):
                if c_op == ("const", 2) and and_op[0] == "and":
                    if {a[1], a[2]} == {and_op[1], and_op[2]}:
                        return normalize(("xor", a[1], a[2]))
    if op == "add":
        # (x + y) + (-2)*(x & y) -> x ^ y (polynomial normal form of subtraction)
        minus2 = (2 ** 64) - 2
        for lhs, rhs in ((a, b), (b, a)):
            if lhs[0] == "add" and rhs[0] == "mul":
                for c_op, and_op in ((rhs[1], rhs[2]), (rhs[2], rhs[1])):
                    if c_op in (("const", -2), ("const", minus2)) and and_op[0] == "and":
                        if {lhs[1], lhs[2]} == {and_op[1], and_op[2]}:
                            return normalize(("xor", lhs[1], lhs[2]))

    return (op,a,b)


def normalize_fixed(node):

    current = node

    for _ in range(16):

        candidate = normalize(current)

        if candidate == current:
            break

        current = candidate

    return current


def score(node):

    return (
        dag_cost(node),
        tree_cost(node),
    )


def optimize(source,parameters):

    best = source

    trace = {
        "source_score":score(source),
        "candidates":[],
        "egraph":None,
        "performance_claim":
            "NOT_MEASURED",
    }

    normalized = normalize_fixed(source)

    from optimizer.polynomial import polynomial_candidate
    _p64 = polynomial_candidate(normalized, 64)
    if _p64 is not None and dag_cost(_p64) <= 2:
        egg, engine_log = _p64, {"skipped": "already_minimal_poly64"}
    else:
        egg,engine_log = run_egraph(
            normalized,parameters
        )

    trace["egraph"] = engine_log

    from optimizer.polynomial import polynomial_candidate
    poly64 = polynomial_candidate(normalized, 64)
    candidates = [
        ("algebra",normalized),
        ("egraph",egg),
        (
            "combined",
            normalize_fixed(egg),
        ),
    ] + ([("poly64", poly64)] if poly64 is not None else [])

    seen = {source}

    for method,candidate in candidates:

        if candidate in seen:
            continue

        seen.add(candidate)

        from verifier.integer_width import prove_width
        z3_fast = prove_width(source, candidate, parameters, 64)
        if z3_fast.get("verdict") == "PASS" and "witness_steps" in z3_fast:
            proof = z3_fast
        else:
            proof = prove(
                source,candidate,parameters
            )
            if proof.get("verdict") == "ABSTAIN":
                proof = z3_fast

        accepted = (
            proof["verdict"] == "PASS"
            and score(candidate) < score(best)
        )

        trace["candidates"].append({
            "method":method,
            "candidate":candidate,
            "score":score(candidate),
            "proof":proof,
            "accepted":accepted,
        })

        if accepted:
            best = candidate

    trace["selected_score"] = score(best)

    return best,trace
