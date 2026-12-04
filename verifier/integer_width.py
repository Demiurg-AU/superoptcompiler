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


def prove_width(
    source,target,parameters,width
):

    if width not in WIDTHS:
        raise ValueError("INVALID_WIDTH")

    variables = {
        name:z3.BitVec(name,width)
        for name in parameters
    }

    solver = z3.Solver()

    solver.set(timeout=10000)

    solver.add(
        z3.simplify(
            symbolic(
                source,variables,width
            )
            != symbolic(
                target,variables,width
            ),
            som=True,
        )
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
