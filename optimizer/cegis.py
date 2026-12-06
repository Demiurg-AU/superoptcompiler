import random
import time
import z3

from superopt import (
    X, MASK, const, cost,
    symbolic, emit_llvm
)
from optimizer.egraph import optimize_egraph
from verifier.ir_verify import verify_ir

OPERATIONS = (
    "add", "sub", "mul",
    "and", "or", "xor",
)

COMMUTATIVE = {
    "add", "mul", "and", "or", "xor"
}

def evaluate(node, x):
    op = node[0]

    if op == "var":
        return x

    if op == "const":
        return node[1]

    a = evaluate(node[1], x)
    b = evaluate(node[2], x)

    if op == "add":
        return (a+b) & MASK
    if op == "sub":
        return (a-b) & MASK
    if op == "mul":
        return (a*b) & MASK
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "xor":
        return a ^ b

    raise ValueError(op)


def counterexample(source, candidate):
    x = z3.BitVec("x", 64)

    solver = z3.Solver()
    solver.set(timeout=2000)

    solver.add(
        symbolic(source, x)
        != symbolic(candidate, x)
    )

    result = solver.check()

    if result == z3.unsat:
        return "PASS", None

    if result == z3.sat:
        value = solver.model().eval(
            x, model_completion=True
        ).as_long()

        return "FAIL", value

    return "ABSTAIN", None


def collect_constants(node):
    if node[0] == "const":
        return {node[1]}

    if node[0] == "var":
        return set()

    return (
        collect_constants(node[1])
        | collect_constants(node[2])
    )


def constant_pool(source):
    values = {
        0, 1, 2, 3, 4,
        7, 8, 15, 16,
        31, 32, 63, 64,
        127, 128, 255, 256,
        MASK,
    }

    original = sorted(
        collect_constants(source)
    )[:16]

    values.update(original)

    for a in original:
        values.add((-a) & MASK)
        values.add((~a) & MASK)

        for b in original:
            values.update({
                (a+b) & MASK,
                (a-b) & MASK,
                (a*b) & MASK,
                a ^ b,
                a & b,
                a | b,
            })

    priority = sorted(
        values,
        key=lambda n: (
            min(n, (1 << 64)-n), n
        ),
    )

    return priority[:32]


def signature(node, samples):
    return tuple(
        evaluate(node, x)
        for x in samples
    )


def synthesize(
    source,
    max_cost=2,
    max_candidates=150000,
    time_budget=8.0,
):
    baseline, egraph_trace = (
        optimize_egraph(source)
    )

    best = baseline

    if verify_ir(
        emit_llvm(source),
        emit_llvm(best),
    )["verdict"] != "PASS":
        raise RuntimeError(
            "Baseline verification failed"
        )

    rng = random.Random(20261204)

    samples = [
        0, 1, 2, 3,
        255, 256,
        1 << 63,
        MASK,
    ]

    samples.extend(
        rng.getrandbits(64)
        for _ in range(8)
    )

    target_signature = signature(
        source, samples
    )

    constants = constant_pool(source)

    levels = {
        0: [X] + [
            const(c) for c in constants
        ]
    }

    trace = {
        "generated": 0,
        "sample_rejected": 0,
        "solver_checks": 0,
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
        "egraph_trace": egraph_trace,
        "search_complete": False,
        "global_optimality": "NOT_PROVEN",
    }

    deadline = (
        time.monotonic() + time_budget
    )

    stop_reason = "BOUNDED_GRAMMAR_EXHAUSTED"

    def finish(reason):
        trace["stop_reason"] = reason
        trace["baseline_cost"] = cost(
            baseline
        )
        trace["final_cost"] = cost(best)

        return best, trace

    limit = min(
        max_cost,
        cost(best)-1,
    )

    if limit < 0:
        return finish("ZERO_COST_BASELINE")

    for depth in range(limit+1):

        if depth == 0:
            candidates = iter(levels[0])

        else:
            levels[depth] = []

            def generate():
                for lc in range(depth):
                    rc = depth-1-lc

                    for a in levels[lc]:
                        for b in levels[rc]:
                            for op in OPERATIONS:

                                if (
                                    op in COMMUTATIVE
                                    and a > b
                                ):
                                    continue

                                yield op, a, b

            candidates = generate()

        for candidate in candidates:

            if (
                trace["generated"]
                >= max_candidates
            ):
                return finish(
                    "CANDIDATE_LIMIT"
                )

            if time.monotonic() > deadline:
                return finish("TIME_LIMIT")

            trace["generated"] += 1

            if (
                depth > 0
                and depth < limit
            ):
                levels[depth].append(
                    candidate
                )

            if signature(
                candidate, samples
            ) != target_signature:

                trace["sample_rejected"] += 1
                continue

            if cost(candidate) >= cost(best):
                continue

            trace["solver_checks"] += 1

            verdict, witness = (
                counterexample(
                    source, candidate
                )
            )

            if verdict == "FAIL":
                trace["counterexamples"].append(
                    {
                        "input": witness,
                        "candidate": candidate,
                    }
                )

                if witness not in samples:
                    samples.append(witness)

                    target_signature = signature(
                        source, samples
                    )

                continue

            if verdict != "PASS":
                continue

            proof = verify_ir(
                emit_llvm(source),
                emit_llvm(candidate),
            )

            if proof["verdict"] != "PASS":
                continue

            best = candidate

            trace["accepted"].append({
                "candidate": candidate,
                "cost": cost(candidate),
                "ast_verification": "PASS",
                "ir_verification": "PASS",
            })

            return finish(
                "VERIFIED_IMPROVEMENT_FOUND"
            )

    trace["search_complete"] = True

    return finish(stop_reason)
