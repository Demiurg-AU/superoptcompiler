import ast

import pytest

from superopt import parse, emit_llvm, cost
from optimizer.affine import superoptimize
from verifier.ir_verify import verify_ir

def expr(value):
    return parse(ast.parse(value, mode="eval"))

@pytest.mark.parametrize("source,target", [
    ("x*3+x*5", "x*8"),
    ("x*7-x*6", "x"),
    ("x+x+x+x", "x*4"),
    ("(x+5)*3", "x*3+15"),
    ("(x+10)-(x+3)", "7"),
    ("x*18446744073709551615+x", "0"),
    ("((x*3)+(x*5))^0", "x*8"),
])
def test_affine(source, target):
    original = expr(source)
    candidate = superoptimize(original)

    assert cost(candidate) <= cost(original)

    assert verify_ir(
        emit_llvm(candidate),
        emit_llvm(expr(target)),
    )["verdict"] == "PASS"

    assert verify_ir(
        emit_llvm(original),
        emit_llvm(candidate),
    )["verdict"] == "PASS"

@pytest.mark.parametrize("source,target", [
    ("x*8", "x*7"),
    ("x+1", "x"),
    ("x^x", "x"),
    ("x&255", "x"),
    ("x*0", "1"),
])
def test_negative_canaries(source, target):
    assert verify_ir(
        emit_llvm(expr(source)),
        emit_llvm(expr(target)),
    )["verdict"] == "FAIL"

def test_unsupported_ir():
    ir = emit_llvm(expr("x+1"))

    malformed = ir.replace(
        "add i64", "add nsw i64"
    )

    assert verify_ir(
        ir, malformed
    )["verdict"] == "ABSTAIN"

def test_undefined_register():
    ir = emit_llvm(expr("x+1"))

    malformed = ir.replace(
        "ret i64 %v1", "ret i64 %missing"
    )

    assert verify_ir(
        ir, malformed
    )["verdict"] == "ABSTAIN"

def test_real_improvement():
    original = expr("x*3+x*5")
    candidate = superoptimize(original)

    assert cost(original) == 3
    assert cost(candidate) == 1
