import ast
import ctypes
import random

import pytest

from superopt import (
    parse,
    optimize,
    verify,
    cost,
    compile_expression,
)

def expr(s):
    return parse(ast.parse(s, mode="eval"))

@pytest.mark.parametrize("source,target", [
    ("x + 0", "x"),
    ("x * 1", "x"),
    ("x - x", "0"),
    ("x ^ x", "0"),
    ("x & x", "x"),
    ("x * 0", "0"),
    ("x + 5", "5 + x"),
    ("(x + 0) * 1", "x"),
])
def test_equivalence(source, target):
    assert verify(expr(source), expr(target)) == "PASS"

@pytest.mark.parametrize("source,target", [
    ("x + 1", "x"),
    ("x * 2", "x"),
    ("x & 1", "x"),
    ("x - 1", "x + 1"),
])
def test_reject_incorrect(source, target):
    assert verify(expr(source), expr(target)) == "FAIL"

def test_optimizer():
    source = expr("((x + 0) * 1) ^ 0")
    result = optimize(source)
    assert cost(result) < cost(source)
    assert verify(source, result) == "PASS"

def test_unsupported():
    with pytest.raises(ValueError):
        expr("open('file')")

def test_native(tmp_path):
    compile_expression(
        "((x * 1) + 0) ^ 0",
        tmp_path,
    )

    original = ctypes.CDLL(
        str(tmp_path / "original.so")
    ).superopt

    optimized = ctypes.CDLL(
        str(tmp_path / "optimized.so")
    ).superopt

    for fn in (original, optimized):
        fn.argtypes = [ctypes.c_uint64]
        fn.restype = ctypes.c_uint64

    rng = random.Random(2026)

    values = [
        0, 1, 2,
        (1 << 63) - 1,
        1 << 63,
        (1 << 64) - 1,
    ]

    values.extend(
        rng.getrandbits(64)
        for _ in range(10000)
    )

    for x in values:
        assert original(x) == optimized(x) == x
