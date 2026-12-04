from superopt import (
    const, X, MASK, cost, optimize, verify
)

def coefficients(node):
    op = node[0]

    if op == "var":
        return 1, 0

    if op == "const":
        return 0, node[1]

    if op not in ("add", "sub", "mul"):
        return None

    left = coefficients(node[1])
    right = coefficients(node[2])

    if left is None or right is None:
        return None

    a, b = left
    c, d = right

    if op == "add":
        return (a+c) & MASK, (b+d) & MASK

    if op == "sub":
        return (a-c) & MASK, (b-d) & MASK

    if a and c:
        return None

    return (
        (a*d+b*c) & MASK,
        (b*d) & MASK,
    )

def normalize(node):
    if node[0] in ("const", "var"):
        return node

    op, left, right = node

    current = (
        op,
        normalize(left),
        normalize(right),
    )

    pair = coefficients(current)

    if pair is None:
        return current

    a, b = pair

    if a == 0:
        return const(b)

    value = X if a == 1 else (
        "mul", X, const(a)
    )

    if b:
        value = ("add", value, const(b))

    return value

def superoptimize(source):
    baseline = optimize(source)
    candidate = optimize(normalize(baseline))

    if cost(candidate) >= cost(baseline):
        return baseline

    if verify(source, candidate) != "PASS":
        return baseline

    return candidate
