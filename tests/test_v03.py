import ast

import pytest

from superopt import parse, cost, verify
from optimizer.affine import superoptimize
from optimizer.egraph import (
    encode, decode, optimize_egraph
)

def expr(text):
    return parse(ast.parse(text, mode="eval"))

@pytest.mark.parametrize("source", [
    "x",
    "x+123",
    "x*x+x*3",
    "(x+3)^(x&255)",
    "x*18446744073709551615",
])
def test_roundtrip(source):
    tree = expr(source)
    assert decode(encode(tree)) == tree

@pytest.mark.parametrize("source", [
    "(x*x)+(x*3)",
    "(x*x)+(x*3)+(x*5)",
    "x&(x|7)",
    "x|(x&255)",
    "(x^17)^17",
    "(x+123)-123",
    "(x&17)|(x&32)",
    "(x*x)-(x*3)",
])
def test_real_egraph(source):
    tree = expr(source)

    result, evidence = optimize_egraph(tree)

    assert evidence
    assert any("engine" in e for e in evidence)

    assert verify(tree, result) == "PASS"

    assert cost(result) <= cost(
        superoptimize(tree)
    )

def test_factorization():
    tree = expr("x*x+x*3")
    result, evidence = optimize_egraph(tree)

    assert cost(tree) == 3
    assert cost(result) == 2

    assert any(
        item.get("accepted")
        for item in evidence
    )

def test_reject_bad_expression():
    with pytest.raises(ValueError):
        decode("(+ x 1) garbage")
