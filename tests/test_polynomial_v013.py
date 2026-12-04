import pytest

from frontend.multivar import (
    parse_expression,
    dag_cost,
)

from optimizer.polynomial import (
    optimize_polynomial,
    prove_i32,
    variables_used,
)

from frontend.vector_i32 import (
    emit,
    prove_bounds,
)

P = ("x","y","z")

EXPR = (
    "x*y+x*z-(y+z)*(x-1)"
)


def parse(text):
    return parse_expression(text,P)


def test_polynomial_reduction():

    node = parse(EXPR)

    target,trace = optimize_polynomial(
        node,P
    )

    assert trace["accepted"]
    assert dag_cost(node) == 7
    assert dag_cost(target) == 1

    assert target == parse("y+z")


def test_unused_input():

    target,_ = optimize_polynomial(
        parse(EXPR),P
    )

    assert variables_used(target) == {
        "y","z"
    }


def test_negative_proof():

    assert prove_i32(
        parse("y+z"),parse("y"),P
    ) == "FAIL"


def test_modular_overflow():

    assert prove_i32(
        parse("x*4294967295+x+y"),
        parse("y"),P,
    ) == "PASS"


def test_bounds():

    assert all(
        result == "PASS"
        for result in prove_bounds().values()
    )


def test_vector_ir():

    ir = emit(parse("y+z"),P)

    assert "vector<8xi32>" in ir

    assert "vector.transfer_read %x[" not in ir

    assert "memref.load %x[" not in ir

    assert ir.count("scf.for") == 2


def test_scalar_ir():

    ir = emit(
        parse("y+z"),P,
        vector=False,
    )

    assert "vector.transfer_read" not in ir

    assert ir.count("scf.for") == 1
