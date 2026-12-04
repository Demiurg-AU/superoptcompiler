import ast

import pytest

from superopt import parse, cost, verify
from optimizer.parametric import (
    synthesize_parameters,
    instantiate,
)

def expr(text):
    return parse(
        ast.parse(text, mode="eval")
    )


@pytest.mark.parametrize(
    "source,target",
    [
        (
            "(x+255)-(x^255)",
            "2*(x&255)",
        ),
        (
            "(x^12345)+2*(x&12345)",
            "x+12345",
        ),
        (
            "(x|98765)+(x&98765)",
            "x+98765",
        ),
        (
            "(x^12345)^(x^98765)",
            "12345^98765",
        ),
    ]
)
def test_parametric_synthesis(source, target):

    original = expr(source)

    candidate, trace = (
        synthesize_parameters(original)
    )

    assert verify(
        original, candidate
    ) == "PASS"

    assert verify(
        candidate, expr(target)
    ) == "PASS"

    assert cost(candidate) <= (
        trace["baseline_cost"]
    )


def test_parameter_instantiation():

    node = (
        "add",
        ("var", "x"),
        ("parameter", "a"),
    )

    assert instantiate(
        node, {"a": 987654321}
    ) == expr("x+987654321")


def test_zero_cost():

    candidate, trace = (
        synthesize_parameters(expr("x"))
    )

    assert cost(candidate) == 0

    assert trace["stop_reason"] == (
        "ZERO_COST_BASELINE"
    )


def test_zero_budget():

    source = expr("(x+255)-(x^255)")

    candidate, trace = (
        synthesize_parameters(
            source,
            time_budget=0,
        )
    )

    assert verify(
        source, candidate
    ) == "PASS"

    assert trace["solver_calls"] == 0


def test_discovery_large_constant():

    source = expr(
        "(x^987654321)+2*(x&987654321)"
    )

    candidate, trace = (
        synthesize_parameters(source)
    )

    assert cost(candidate) == 1

    assert verify(
        source, candidate
    ) == "PASS"

    assert trace["accepted"]
