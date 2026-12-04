import ast

from superopt import parse, emit_llvm
from verifier.ir_verify import verify_ir

def expr(text):
    return parse(
        ast.parse(text,mode="eval")
    )


def test_emitter_declares_defined_input():

    ir = emit_llvm(expr("x+1"))

    assert (
        "@superopt(i64 noundef %x)"
        in ir
    )


def test_defined_input_equivalence():

    a = emit_llvm(
        expr("(x+255)-(x^255)")
    )

    b = emit_llvm(
        expr("(x*2)&511")
    )

    assert verify_ir(
        a,b
    )["verdict"] == "PASS"


def test_defined_input_negative():

    a = emit_llvm(expr("x+1"))
    b = emit_llvm(expr("x"))

    assert verify_ir(
        a,b
    )["verdict"] == "FAIL"
