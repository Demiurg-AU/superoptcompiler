import ast

import pytest

from superopt import parse, verify
from optimizer.machine import (
    normalize,
    machine_cost,
    machine_optimize,
    rank,
)

def expr(text):
    return parse(
        ast.parse(text, mode="eval")
    )


@pytest.mark.parametrize(
    "source,target",
    [
        (
            "(x*3999196469104984066)&511",
            "(x*2)&511",
        ),
        (
            "(x*4107592926735892482)&131071",
            "(x*2)&131071",
        ),
        (
            "(x+65537)&255",
            "(x+1)&255",
        ),
        (
            "(x^65537)&255",
            "(x^1)&255",
        ),
        (
            "(x*65539)&255",
            "(x*3)&255",
        ),
    ]
)
def test_normalization(source,target):

    result = normalize(expr(source))

    assert result == expr(target)

    assert verify(
        expr(source), result
    ) == "PASS"


def test_full_width_preservation():

    source = expr(
        "x*3999196469104984066"
    )

    assert normalize(source) == source


def test_machine_model():

    metrics = machine_cost(
        expr("x+255")
    )

    assert metrics["code_bytes"] > 0

    assert (
        metrics["instructions_without_ret"]
        > 0
    )

    assert (
        metrics["estimated_throughput_cycles"]
        > 0
    )


def test_machine_selection():

    source = expr(
        "2*(x|255)-(x^255)"
    )

    candidate, trace = (
        machine_optimize(source)
    )

    assert verify(
        source,candidate
    ) == "PASS"

    assert rank(
        trace["selected"]
    ) <= rank(
        trace["baseline"]
    )


def test_normalized_constant_cost():

    a = expr(
        "(x*3999196469104984066)&511"
    )

    b = normalize(a)

    assert rank(
        machine_cost(b)
    ) <= rank(
        machine_cost(a)
    )
