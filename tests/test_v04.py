import ast

import pytest

from superopt import (
    parse, cost, verify, emit_llvm
)
from optimizer.cegis import (
    synthesize, counterexample,
    evaluate, constant_pool
)
from optimizer.egraph import optimize_egraph
from verifier.ir_verify import verify_ir

def expr(text):
    return parse(
        ast.parse(text, mode="eval")
    )


@pytest.mark.parametrize(
    "source,target",
    [
        ("x+1", "x"),
        ("x*2", "x"),
        ("x&255", "x"),
        ("x^128", "x"),
        ("x*x", "x"),
    ]
)
def test_counterexamples(source, target):

    a = expr(source)
    b = expr(target)

    verdict, witness = counterexample(a,b)

    assert verdict == "FAIL"
    assert witness is not None

    assert (
        evaluate(a,witness)
        != evaluate(b,witness)
    )


@pytest.mark.parametrize(
    "source",
    [
        "(x^255)^(x^127)",
        "(x&15)+(x&240)",
        "(x|255)-(x&255)",
        "(x^255)+2*(x&255)",
        "(x+255)-(x^255)",
        "(x|7)^(x&7)",
        "(x*x)+(x*3)",
        "(x&255)|(x&65280)",
    ]
)
def test_synthesis_correctness(source):

    original = expr(source)

    candidate, trace = synthesize(
        original
    )

    assert verify(
        original,candidate
    ) == "PASS"

    assert verify_ir(
        emit_llvm(original),
        emit_llvm(candidate),
    )["verdict"] == "PASS"

    assert cost(candidate) <= (
        trace["baseline_cost"]
    )


def test_discovery():
    source = expr(
        "(x^255)^(x^127)"
    )

    candidate, trace = synthesize(
        source
    )

    assert cost(candidate) == 0
    assert evaluate(candidate,0) == 128


def test_constant_pool():
    pool = constant_pool(
        expr("x+7+11")
    )

    assert len(pool) <= 32
    assert 0 in pool


def test_budget():
    source = expr(
        "(x^255)^(x^127)"
    )

    candidate, trace = synthesize(
        source,
        max_candidates=0,
    )

    assert trace["generated"] == 0

    assert verify(
        source,candidate
    ) == "PASS"
