import pytest

from frontend.multivar import parse_expression

from verifier.integer_width import (
    prove_width,
    emit_width,
)

from benchmarks.external_integer import (
    extract,
    translate,
)

P = ("x","y")


@pytest.mark.parametrize(
    "width",[8,16,32,64]
)
def test_modular_identity(width):

    source = parse_expression(
        "(x|y)+(x&y)",P
    )

    target = parse_expression(
        "x+y",P
    )

    assert prove_width(
        source,target,P,width
    )["verdict"] == "PASS"


@pytest.mark.parametrize(
    "width",[8,16,32,64]
)
def test_wrong_candidate(width):

    source = parse_expression(
        "x+y",P
    )

    target = parse_expression(
        "x-y",P
    )

    assert prove_width(
        source,target,P,width
    )["verdict"] == "FAIL"


@pytest.mark.parametrize(
    "width",[8,16,32,64]
)
def test_import(width):

    text = f"""
define i{width} @f(
    i{width} %a, i{width} %b
) {{
entry:
  %r = add i{width} %a, %b
  ret i{width} %r
}}
"""

    result = translate(
        next(extract(text))
    )

    assert result["width"] == width

    assert result["expression"] == "(x+y)"

    assert result["parameters"] == P


def test_reject_nsw():

    text = """
define i32 @f(i32 %a, i32 %b) {
entry:
  %r = add nsw i32 %a, %b
  ret i32 %r
}
"""

    with pytest.raises(ValueError):

        translate(
            next(extract(text))
        )


def test_reject_range():

    text = """
define i32 @f(i32 range(i32 0, 10) %a) {
entry:
  %r = add i32 %a, 1
  ret i32 %r
}
"""

    assert list(extract(text)) == []


def test_width_emission():

    node = parse_expression(
        "(x+y)*3",P
    )

    ir = emit_width(node,P,16)

    assert "define i16" in ir

    assert "mul i16" in ir
