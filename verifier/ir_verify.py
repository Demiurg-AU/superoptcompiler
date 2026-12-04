import re
import subprocess

MASK = (1 << 64) - 1

OPS = {
    "add": "bvadd",
    "sub": "bvsub",
    "mul": "bvmul",
    "and": "bvand",
    "or": "bvor",
    "xor": "bvxor",
}

REGISTER = r"%[A-Za-z0-9_]+"
OPERAND = rf"(?:{REGISTER}|-?[0-9]+)"

def translate_ir(ir):
    lines = [
        line.strip()
        for line in ir.splitlines()
        if line.strip()
    ]

    if lines[:2] != [
        "define i64 @superopt(i64 noundef %x) {",
        "entry:",
    ] or lines[-1:] != ["}"]:
        raise ValueError("Unsupported LLVM function")

    values = {"%x": "input_x"}
    definitions = []

    def operand(token):
        if token.startswith("%"):
            if token not in values:
                raise ValueError("Undefined register")
            return values[token]

        value = int(token) & MASK
        return f"(_ bv{value} 64)"

    for index, line in enumerate(lines[2:-1]):
        ret = re.fullmatch(
            rf"ret i64 ({OPERAND})", line
        )

        if ret:
            if index != len(lines[2:-1]) - 1:
                raise ValueError("Unexpected instruction after return")

            expression = operand(ret.group(1))

            for name, body in reversed(definitions):
                expression = (
                    f"(let (({name} {body})) {expression})"
                )

            return expression

        match = re.fullmatch(
            rf"({REGISTER}) = "
            rf"(add|sub|mul|and|or|xor) "
            rf"i64 ({OPERAND}), ({OPERAND})",
            line,
        )

        if not match:
            raise ValueError(
                f"Unsupported instruction: {line}"
            )

        reg, op, a, b = match.groups()

        if reg in values:
            raise ValueError("Duplicate register")

        body = (
            f"({OPS[op]} "
            f"{operand(a)} {operand(b)})"
        )

        name = f"v{len(definitions)}"
        definitions.append((name, body))
        values[reg] = name

    raise ValueError("Missing return")

def verify_ir(source, target):
    try:
        a = translate_ir(source)
        b = translate_ir(target)
    except ValueError as exc:
        return {
            "verdict": "ABSTAIN",
            "reason": str(exc),
        }

    smt = (
        "(set-logic QF_BV)\n"
        "(declare-fun input_x () (_ BitVec 64))\n"
        f"(assert (not (= {a} {b})))\n"
        "(check-sat)\n"
    )

    try:
        result = subprocess.run(
            ["/usr/bin/z3", "-in", "-T:10"],
            input=smt,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "verdict": "ABSTAIN",
            "reason": str(exc),
        }

    answer = result.stdout.strip()

    verdict = "ABSTAIN"

    if result.returncode == 0:
        if answer == "unsat":
            verdict = "PASS"
        elif answer == "sat":
            verdict = "FAIL"

    return {
        "verdict": verdict,
        "solver_output": answer,
        "solver_exit_code": result.returncode,
        "smtlib": smt,
    }
