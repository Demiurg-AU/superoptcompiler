import pathlib
import re
import subprocess

from superopt import (
    X, const, cost, optimize, verify, emit_llvm
)
from optimizer.affine import superoptimize
from verifier.ir_verify import verify_ir

ROOT = pathlib.Path(__file__).resolve().parents[1]

ENGINE = (
    ROOT / "engine/egraph/target/release/superopt-egraph"
)

SYMBOLS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "and": "&",
    "or": "|",
    "xor": "^",
}

REVERSE = {
    value: key for key, value in SYMBOLS.items()
}

def encode(node):
    if node[0] == "var":
        return "x"

    if node[0] == "const":
        return str(node[1])

    return (
        f"({SYMBOLS[node[0]]} "
        f"{encode(node[1])} "
        f"{encode(node[2])})"
    )

def decode(text):
    tokens = re.findall(r"\(|\)|[^\s()]+", text)
    index = 0

    def parse():
        nonlocal index

        if index >= len(tokens):
            raise ValueError("Unexpected end")

        token = tokens[index]
        index += 1

        if token == "x":
            return X

        if token == "(":
            if index >= len(tokens):
                raise ValueError("Missing operator")

            op = REVERSE[tokens[index]]
            index += 1

            a = parse()
            b = parse()

            if index >= len(tokens) or tokens[index] != ")":
                raise ValueError("Unclosed expression")

            index += 1
            return op, a, b

        if re.fullmatch(r"[0-9]+", token):
            return const(int(token))

        raise ValueError("Unsupported token")

    result = parse()

    if index != len(tokens):
        raise ValueError("Trailing tokens")

    return result

def optimize_egraph(source):
    baseline = superoptimize(source)

    # Explore alternatives before and after affine folding.
    seeds = [source, baseline]

    best = baseline
    evidence = []

    for seed in seeds:
        try:
            run = subprocess.run(
                [str(ENGINE), encode(seed)],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )

            candidate = superoptimize(
                decode(run.stdout.strip())
            )

            ast_status = verify(source, candidate)

            ir_status = verify_ir(
                emit_llvm(source),
                emit_llvm(candidate),
            )["verdict"]

            accepted = (
                ast_status == "PASS"
                and ir_status == "PASS"
                and cost(candidate) < cost(best)
            )

            if accepted:
                best = candidate

            evidence.append({
                "seed": encode(seed),
                "candidate": encode(candidate),
                "cost": cost(candidate),
                "ast_verification": ast_status,
                "ir_verification": ir_status,
                "accepted": accepted,
                "engine": run.stderr.strip(),
            })

        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
        ) as exc:
            evidence.append({
                "verdict": "ABSTAIN",
                "reason": str(exc),
            })

    return best, evidence
