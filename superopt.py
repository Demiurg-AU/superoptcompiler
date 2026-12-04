#!/usr/bin/env python3

import argparse
import ast
import hashlib
import json
import pathlib
import subprocess
import time
import z3

MASK = (1 << 64) - 1
X = ("var", "x")

OPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
}

def const(value):
    return ("const", value & MASK)

def parse(node):
    if isinstance(node, ast.Expression):
        return parse(node.body)

    if isinstance(node, ast.Name) and node.id == "x":
        return X

    if isinstance(node, ast.Constant):
        if type(node.value) is int:
            return const(node.value)

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return ("sub", const(0), parse(node.operand))

    if isinstance(node, ast.BinOp):
        op = OPS.get(type(node.op))
        if op:
            return (op, parse(node.left), parse(node.right))

    raise ValueError("Unsupported expression")

def symbolic(node, x):
    op = node[0]

    if op == "var":
        return x

    if op == "const":
        return z3.BitVecVal(node[1], 64)

    a = symbolic(node[1], x)
    b = symbolic(node[2], x)

    return {
        "add": lambda: a + b,
        "sub": lambda: a - b,
        "mul": lambda: a * b,
        "and": lambda: a & b,
        "or": lambda: a | b,
        "xor": lambda: a ^ b,
    }[op]()

def verify(source, target):
    x = z3.BitVec("x", 64)
    solver = z3.Solver()
    solver.set(timeout=5000)
    solver.add(symbolic(source, x) != symbolic(target, x))

    result = solver.check()

    if result == z3.unsat:
        return "PASS"

    if result == z3.sat:
        return "FAIL"

    return "ABSTAIN"

def cost(node):
    if node[0] in ("var", "const"):
        return 0
    return 1 + cost(node[1]) + cost(node[2])

def rewrite(node):
    if node[0] in ("var", "const"):
        return node

    op, a, b = node
    a = rewrite(a)
    b = rewrite(b)

    zero = const(0)
    one = const(1)

    if op in ("add", "or", "xor"):
        if b == zero:
            return a
        if a == zero:
            return b

    if op == "sub":
        if b == zero:
            return a
        if a == b:
            return zero

    if op == "mul":
        if a == zero or b == zero:
            return zero
        if a == one:
            return b
        if b == one:
            return a

    if op == "and":
        if a == zero or b == zero:
            return zero
        if a == b:
            return a
        if b == const(MASK):
            return a
        if a == const(MASK):
            return b

    if op == "or" and a == b:
        return a

    if op == "xor" and a == b:
        return zero

    if a[0] == b[0] == "const":
        value = z3.simplify(
            symbolic((op, a, b), z3.BitVec("x", 64))
        )
        return const(value.as_long())

    return (op, a, b)

def optimize(source):
    current = source

    for _ in range(32):
        candidate = rewrite(current)

        if candidate == current:
            break

        if cost(candidate) >= cost(current):
            break

        if verify(source, candidate) != "PASS":
            break

        current = candidate

    return current

def emit_llvm(node):
    lines = []
    counter = 0

    def emit(n):
        nonlocal counter

        op = n[0]

        if op == "var":
            return "%x"

        if op == "const":
            return str(n[1])

        a = emit(n[1])
        b = emit(n[2])

        counter += 1
        reg = f"%v{counter}"

        lines.append(f"  {reg} = {op} i64 {a}, {b}")
        return reg

    result = emit(node)

    return "\n".join([
        "define i64 @superopt(i64 noundef %x) {",
        "entry:",
        *lines,
        f"  ret i64 {result}",
        "}",
        "",
    ])

def compile_expression(expression, output):
    source = parse(ast.parse(expression, mode="eval"))
    target = optimize(source)
    verdict = verify(source, target)

    if verdict != "PASS":
        raise RuntimeError(f"Verification: {verdict}")

    output.mkdir(parents=True, exist_ok=True)

    original_ir = emit_llvm(source)
    optimized_ir = emit_llvm(target)

    (output / "original.ll").write_text(original_ir)
    (output / "optimized.ll").write_text(optimized_ir)

    for name in ("original", "optimized"):
        subprocess.run([
            "opt-22",
            "-passes=verify",
            "-disable-output",
            str(output / f"{name}.ll"),
        ], check=True, timeout=30)

        subprocess.run([
            "clang-22",
            "-O2",
            "-shared",
            "-fPIC",
            str(output / f"{name}.ll"),
            "-o",
            str(output / f"{name}.so"),
        ], check=True, timeout=30)

    report = {
        "project": "SuperOptCompiler",
        "expression": expression,
        "semantic_domain": "64-bit modular integers",
        "verification": verdict,
        "original_operations": cost(source),
        "optimized_operations": cost(target),
        "original_sha256": hashlib.sha256(
            original_ir.encode()
        ).hexdigest(),
        "optimized_sha256": hashlib.sha256(
            optimized_ir.encode()
        ).hexdigest(),
        "llvm_verifier": "PASS",
        "native_compilation": "PASS",
    }

    (output / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("expression")
    parser.add_argument(
        "--output",
        default="evidence/core-v01",
    )

    args = parser.parse_args()
    compile_expression(
        args.expression,
        pathlib.Path(args.output),
    )

if __name__ == "__main__":
    main()
