import ast
import pytest

from superopt import parse, emit_llvm
from verifier.contract import (
    defined_input_contract,
    TRIPLE,
)

def expr(text):
    return parse(ast.parse(text, mode="eval"))

def test_real_line_breaks():
    ir = defined_input_contract(
        emit_llvm(expr("x+1"))
    )
    assert ir.splitlines()[0] == TRIPLE
    assert "\\n" not in ir
    assert len(ir.splitlines()) >= 5

def test_idempotent_contract():
    ir = defined_input_contract(
        emit_llvm(expr("x"))
    )
    assert defined_input_contract(ir) == ir

def test_noundef_contract():
    ir = defined_input_contract(
        emit_llvm(expr("x+1"))
    )
    assert "i64 noundef %x" in ir

def test_wrong_target_rejected():
    ir = (
        'target triple = "aarch64-linux-gnu"\n'
        + emit_llvm(expr("x"))
    )
    with pytest.raises(ValueError):
        defined_input_contract(ir)

def test_literal_newline_rejected():
    ir = emit_llvm(expr("x")).replace(
        "\n", "\\n"
    )
    with pytest.raises(ValueError):
        defined_input_contract(ir)
