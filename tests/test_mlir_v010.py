import pytest

from frontend.mlir_frontend import (
    parse_expression,
    emit_mlir,
    lower_mlir,
    canonical_llvm,
    verify_lowering,
)


@pytest.mark.parametrize(
    "expression,operation",
    [
        ("x+1", "arith.addi"),
        ("x-1", "arith.subi"),
        ("x*3", "arith.muli"),
        ("x&255", "arith.andi"),
        ("x|255", "arith.ori"),
        ("x^255", "arith.xori"),
    ],
)
def test_mlir_operations(expression,operation):

    result = emit_mlir(
        parse_expression(expression)
    )

    assert operation in result


def test_negative_constant():

    result = emit_mlir(
        parse_expression(
            "x+18446744073709551615"
        )
    )

    assert "arith.constant -1" in result


def test_common_subexpressions():

    result = emit_mlir(
        parse_expression(
            "(x+3)*(x+3)"
        )
    )

    assert result.count(
        "arith.addi"
    ) == 1


def test_real_lowering(tmp_path):

    node = parse_expression(
        "(x+3)*(x+3)"
    )

    result = lower_mlir(
        node,tmp_path
    )

    assert "define i64 @superopt" in result

    assert "noundef" in result


def test_contract_loss_rejected():

    with pytest.raises(RuntimeError):

        canonical_llvm(
            "define i64 @superopt(i64 %x) {}"
        )


def test_alive2_lowering(tmp_path):

    node = parse_expression(
        "(x^255)+2*(x&255)"
    )

    ir = lower_mlir(
        node,tmp_path/"lowering"
    )

    result = verify_lowering(
        node,ir,tmp_path/"proof"
    )

    assert result["verdict"] == "PASS"
