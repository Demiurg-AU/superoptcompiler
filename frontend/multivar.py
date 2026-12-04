import ast
import re
import operator
import pathlib

import z3

from frontend.mlir_frontend import (
    run,
    verify_bidirectional,
    compile_native,
)

MASK = (1 << 64)-1

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'

AST_OPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
}

MLIR_OPS = {
    "add": "arith.addi",
    "sub": "arith.subi",
    "mul": "arith.muli",
    "and": "arith.andi",
    "or": "arith.ori",
    "xor": "arith.xori",
}

OPERATORS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "and": operator.and_,
    "or": operator.or_,
    "xor": operator.xor,
}

COMMUTATIVE = {
    "add", "mul", "and", "or", "xor"
}


def constant(value):
    return ("const", value & MASK)


def validate_parameters(parameters):

    parameters = tuple(parameters)

    if not 1 <= len(parameters) <= 8:
        raise ValueError("PARAMETER_COUNT")

    if len(set(parameters)) != len(parameters):
        raise ValueError("DUPLICATE_PARAMETER")

    for name in parameters:
        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9]*",
            name,
        ):
            raise ValueError("INVALID_PARAMETER")

    return parameters


def parse_expression(text, parameters):

    parameters = validate_parameters(parameters)

    def convert(node):

        if isinstance(node, ast.Name):

            if node.id not in parameters:
                raise ValueError(
                    "UNDECLARED_VARIABLE"
                )

            return ("var",node.id)

        if isinstance(node,ast.Constant):

            if type(node.value) is not int:
                raise ValueError(
                    "INTEGER_REQUIRED"
                )

            return constant(node.value)

        if isinstance(node,ast.UnaryOp):

            if isinstance(node.op,ast.USub):

                return (
                    "sub",
                    constant(0),
                    convert(node.operand),
                )

            if isinstance(node.op,ast.Invert):

                return (
                    "xor",
                    convert(node.operand),
                    constant(MASK),
                )

        if isinstance(node,ast.BinOp):

            op = AST_OPS.get(type(node.op))

            if op:

                return (
                    op,
                    convert(node.left),
                    convert(node.right),
                )

        raise ValueError(
            "UNSUPPORTED_SYNTAX"
        )

    parsed = ast.parse(text,mode="eval")

    if sum(1 for _ in ast.walk(parsed)) > 4096:
        raise ValueError("EXPRESSION_TOO_LARGE")

    return convert(parsed.body)


def evaluate(node, values):

    op = node[0]

    if op == "var":
        return values[node[1]] & MASK

    if op == "const":
        return node[1]

    a = evaluate(node[1],values)
    b = evaluate(node[2],values)

    return OPERATORS[op](a,b) & MASK


def symbolic(node,variables):

    op = node[0]

    if op == "var":
        return variables[node[1]]

    if op == "const":
        return z3.BitVecVal(node[1],64)

    return OPERATORS[op](
        symbolic(node[1],variables),
        symbolic(node[2],variables),
    )


def prove(a,b,parameters):

    variables = {
        name: z3.BitVec(name,64)
        for name in parameters
    }

    left = symbolic(a,variables)
    right = symbolic(b,variables)

    difference = z3.simplify(
        left != right,
        som=True,
    )

    solver = z3.Solver()
    solver.set(timeout=10000)
    solver.add(difference)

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


def tree_cost(node):

    if node[0] in ("const","var"):
        return 0

    return (
        1
        + tree_cost(node[1])
        + tree_cost(node[2])
    )


def dag_cost(node):

    seen = set()

    def visit(value):

        if value in seen:
            return

        seen.add(value)

        if value[0] not in ("var","const"):
            visit(value[1])
            visit(value[2])

    visit(node)

    return sum(
        item[0] not in ("var","const")
        for item in seen
    )


def emit_llvm(node,parameters):

    parameters = validate_parameters(parameters)

    arguments = ", ".join(
        f"i64 noundef %arg{i}"
        for i in range(len(parameters))
    )

    variables = {
        name:f"%arg{i}"
        for i,name in enumerate(parameters)
    }

    lines = [
        TRIPLE,
        "",
        f"define i64 @superopt({arguments}) {{",
        "entry:",
    ]

    counter = 0

    # Direct tree emission.
    # This reference deliberately does not use CSE.

    def lower(value):

        nonlocal counter

        op = value[0]

        if op == "var":
            return variables[value[1]]

        if op == "const":

            number = value[1]

            if number >= 1 << 63:
                number -= 1 << 64

            return str(number)

        a = lower(value[1])
        b = lower(value[2])

        counter += 1
        result = f"%v{counter}"

        lines.append(
            f"  {result} = {op} i64 {a}, {b}"
        )

        return result

    result = lower(node)

    lines.extend([
        f"  ret i64 {result}",
        "}",
    ])

    return "\n".join(lines)+"\n"


def emit_mlir(node,parameters):

    parameters = validate_parameters(parameters)

    arguments = ", ".join(
        f"%arg{i}: i64 {{llvm.noundef}}"
        for i in range(len(parameters))
    )

    variables = {
        name:f"%arg{i}"
        for i,name in enumerate(parameters)
    }

    lines = [
        "module {",
        f"  func.func @superopt({arguments}) -> i64 {{",
    ]

    cache = {}

    def lower(value):

        if value in cache:
            return cache[value]

        op = value[0]

        if op == "var":
            return variables[value[1]]

        if op == "const":

            number = value[1]

            if number >= 1 << 63:
                number -= 1 << 64

            instruction = (
                f"arith.constant {number} : i64"
            )

        else:

            a = lower(value[1])
            b = lower(value[2])

            instruction = (
                f"{MLIR_OPS[op]} {a}, {b} : i64"
            )

        result = f"%v{len(cache)}"

        lines.append(
            f"    {result} = {instruction}"
        )

        cache[value] = result

        return result

    result = lower(node)

    lines.extend([
        f"    return {result} : i64",
        "  }",
        "}",
    ])

    return "\n".join(lines)+"\n"


def lower_mlir(node,parameters,directory):

    directory = pathlib.Path(directory)
    directory.mkdir(
        parents=True,exist_ok=True
    )

    source = directory/"source.mlir"
    optimized = directory/"optimized.mlir"
    dialect = directory/"llvm-dialect.mlir"
    translated = directory/"translated.ll"
    final = directory/"lowered.ll"

    source.write_text(
        emit_mlir(node,parameters)
    )

    run([
        "mlir-opt-22",
        source,
        "--canonicalize",
        "--cse",
        "-o",optimized,
    ])

    run([
        "mlir-opt-22",
        optimized,
        "--convert-arith-to-llvm",
        "--convert-func-to-llvm",
        "--reconcile-unrealized-casts",
        "-o",dialect,
    ])

    run([
        "mlir-translate-22",
        "--mlir-to-llvmir",
        dialect,
        "-o",translated,
    ])

    ir = translated.read_text()

    signature = re.search(
        r"define\s+i64\s+@superopt\(([^)]*)\)",
        ir,
    )

    if not signature:
        raise RuntimeError(
            "FUNCTION_SIGNATURE_LOST"
        )

    arguments = signature.group(1).split(",")

    if len(arguments) != len(parameters):
        raise RuntimeError(
            "PARAMETER_COUNT_CHANGED"
        )

    for argument in arguments:

        if not re.fullmatch(
            r"\s*i64\s+noundef\s+%[\w.]+\s*",
            argument,
        ):
            raise RuntimeError(
                "NOUNDEF_CONTRACT_LOST"
            )

    headers = [
        line.strip()
        for line in ir.splitlines()
        if line.strip().startswith(
            "target triple"
        )
    ]

    if headers and headers != [TRIPLE]:
        raise RuntimeError("TARGET_MISMATCH")

    if not headers:
        ir = TRIPLE+"\n"+ir

    final.write_text(ir)

    run([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        final,
    ])

    return ir
