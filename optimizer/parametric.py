import random
import time
import z3

from superopt import (
    X, MASK, const, cost,
    symbolic, emit_llvm
)
from optimizer.cegis import (
    evaluate, counterexample
)
from optimizer.egraph import optimize_egraph
from verifier.ir_verify import verify_ir

OPS = (
    "add", "sub", "mul",
    "and", "or", "xor",
)

def operation(op, a, b):
    return {
        "add": lambda: a+b,
        "sub": lambda: a-b,
        "mul": lambda: a*b,
        "and": lambda: a&b,
        "or": lambda: a|b,
        "xor": lambda: a^b,
    }[op]()


def instantiate(node, values):
    if node[0] == "parameter":
        return const(values[node[1]])

    if node[0] in ("var", "const"):
        return node

    return (
        node[0],
        instantiate(node[1], values),
        instantiate(node[2], values),
    )


def symbolic_template(node, x, params):
    op = node[0]

    if op == "parameter":
        return params[node[1]]

    if op == "var":
        return x

    if op == "const":
        return z3.BitVecVal(node[1], 64)

    return operation(
        op,
        symbolic_template(node[1], x, params),
        symbolic_template(node[2], x, params),
    )


def templates():
    a = ("parameter", "a")
    b = ("parameter", "b")

    yield a

    for op in OPS:
        yield op, X, a
        yield op, a, X

    for inner in OPS:
        for outer in OPS:

            yield (
                outer,
                (inner, X, a),
                b,
            )

            yield (
                outer,
                b,
                (inner, X, a),
            )


def synthesize_parameters(
    source,
    time_budget=15.0,
    max_rounds=8,
):
    baseline, _ = optimize_egraph(source)
    best = baseline

    rng = random.Random(20261204)

    samples = [
        0, 1, 2, 255, 256,
        65535, 1 << 63, MASK,
    ]

    samples.extend(
        rng.getrandbits(64)
        for _ in range(8)
    )

    trace = {
        "templates_checked": 0,
        "solver_calls": 0,
        "counterexamples": [],
        "accepted": (
            [{
                "method": "egraph",
                "candidate": baseline,
                "cost": cost(baseline),
                "ir_verification": "PASS",
            }]
            if baseline != source
            else []
        ),
        "baseline_cost": cost(baseline),
        "timeouts": 0,
    }

    deadline = time.monotonic() + time_budget

    def finish(reason):
        trace["stop_reason"] = reason
        trace["final_cost"] = cost(best)

        return best, trace

    if cost(best) == 0:
        return finish("ZERO_COST_BASELINE")

    for template in templates():

        if time.monotonic() >= deadline:
            return finish("TIME_LIMIT")

        def template_cost(node):
            if node[0] in (
                "parameter", "var", "const"
            ):
                return 0

            return (
                1
                + template_cost(node[1])
                + template_cost(node[2])
            )

        if template_cost(template) >= cost(best):
            continue

        trace["templates_checked"] += 1

        params = {
            "a": z3.BitVec("a", 64),
            "b": z3.BitVec("b", 64),
        }

        solver = z3.Solver()

        for value in samples:
            solver.add(
                symbolic_template(
                    template,
                    z3.BitVecVal(value, 64),
                    params,
                )
                == z3.BitVecVal(
                    evaluate(source, value),
                    64,
                )
            )

        for _ in range(max_rounds):

            remaining = (
                deadline - time.monotonic()
            )

            if remaining <= 0:
                return finish("TIME_LIMIT")

            solver.set(
                timeout=max(
                    1,
                    min(500, int(remaining*1000)),
                )
            )

            trace["solver_calls"] += 1

            result = solver.check()

            if result == z3.unknown:
                trace["timeouts"] += 1
                break

            if result != z3.sat:
                break

            model = solver.model()

            values = {
                name: model.eval(
                    param,
                    model_completion=True,
                ).as_long()
                for name, param in params.items()
            }

            candidate = instantiate(
                template, values
            )

            verdict, witness = counterexample(
                source, candidate
            )

            if verdict == "FAIL":

                trace["counterexamples"].append({
                    "input": witness,
                    "parameters": values,
                })

                if witness not in samples:
                    samples.append(witness)

                solver.add(
                    symbolic_template(
                        template,
                        z3.BitVecVal(witness, 64),
                        params,
                    )
                    == z3.BitVecVal(
                        evaluate(source, witness),
                        64,
                    )
                )

                continue

            if verdict != "PASS":
                break

            proof = verify_ir(
                emit_llvm(source),
                emit_llvm(candidate),
            )

            if proof["verdict"] != "PASS":
                break

            if cost(candidate) < cost(best):
                best = candidate

                trace["accepted"].append({
                    "candidate": candidate,
                    "parameters": values,
                    "cost": cost(candidate),
                    "ast_verification": "PASS",
                    "ir_verification": "PASS",
                })

            break

        if cost(best) == 0:
            return finish("ZERO_COST_RESULT")

    return finish("TEMPLATE_SEARCH_FINISHED")
