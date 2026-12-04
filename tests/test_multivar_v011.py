import pytest

from frontend.multivar import (
    parse_expression,
    evaluate,
    prove,
    dag_cost,
    tree_cost,
    emit_mlir,
    lower_mlir,
    emit_llvm,
    verify_bidirectional,
)

from optimizer.multivar import optimize

P = ("x","y","z")


def expr(text):
    return parse_expression(text,P)


@pytest.mark.parametrize(
    "source,target",
    [
        ("x+y","y+x"),
        ("x*y+x*z","x*(y+z)"),
        ("(x|y)+(x&y)","x+y"),
        ("(x^y)+2*(x&y)","x+y"),
        ("(x|y)-(x&y)","x^y"),
    ],
)
def test_equivalence(source,target):

    assert prove(
        expr(source),expr(target),P
    )["verdict"] == "PASS"


@pytest.mark.parametrize(
    "source,target",
    [
        ("x+y","x"),
        ("x*y","x+y"),
        ("x^y","x|y"),
        ("x+z","x+y"),
    ],
)
def test_negative(source,target):

    a,b = expr(source),expr(target)

    proof = prove(a,b,P)

    assert proof["verdict"] == "FAIL"

    values = proof["counterexample"]

    assert evaluate(a,values) != evaluate(b,values)


def test_dag():

    node = expr("(x+y)*(x+y)")

    assert tree_cost(node) == 3

    assert dag_cost(node) == 2

    assert emit_mlir(node,P).count(
        "arith.addi"
    ) == 1


@pytest.mark.parametrize(
    "source",
    [
        "unknown+1",
        "x/2",
        "x**2",
        "f(x)",
        "True",
    ],
)
def test_reject_unsupported(source):

    with pytest.raises(ValueError):
        expr(source)


def test_duplicate_parameters():

    with pytest.raises(ValueError):

        parse_expression(
            "x+1",("x","x")
        )


def test_optimizer():

    node = expr("(x|y)+(x&y)")

    candidate,trace = optimize(node,P)

    assert prove(
        node,candidate,P
    )["verdict"] == "PASS"

    assert dag_cost(candidate) == 1

    assert trace["egraph"] is not None


def test_native_mlir_contract(tmp_path):

    node = expr("(x+y)*z")

    ir = lower_mlir(
        node,P,tmp_path/"lowering"
    )

    proof = verify_bidirectional(
        emit_llvm(node,P),
        ir,
        tmp_path/"proof",
    )

    assert proof["verdict"] == "PASS"
