"""INT F11: registry of NUMERIC assertions in a test file (static, python ast), built before a witness run.

A perturbation witness (M) may count as PASS only if the perturbed run fails with AssertionError raised
at one of these lines. Numeric means:
  * an `assert` whose expression calls array_equal / allclose / isclose / array_almost_equal /
    array_equiv / any np.testing.assert_*, or contains an ordering comparison (<, <=, >, >=);
  * a statement that is a call to np.testing.assert_* (or numpy.testing.assert_*).
A plain `==` between values without a numpy comparison call is NOT numeric (string/flag checks).
Every line of a multi-line statement is registered."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

NUMERIC_FUNCS = {"array_equal", "allclose", "isclose", "array_almost_equal", "array_equiv"}


def _fname(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _is_testing_assert(call: ast.Call) -> bool:
    return _fname(call).startswith("assert_") and "testing" in ast.unparse(call.func)


def _numeric_expr(e: ast.AST) -> bool:
    for n in ast.walk(e):
        if isinstance(n, ast.Call) and (_fname(n) in NUMERIC_FUNCS or _is_testing_assert(n)):
            return True
        if isinstance(n, ast.Compare) and any(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in n.ops):
            return True
    return False


def numeric_lines(path: str | Path) -> list[int]:
    tree = ast.parse(Path(path).read_text())
    lines: set[int] = set()
    for n in ast.walk(tree):
        hit = (isinstance(n, ast.Assert) and _numeric_expr(n.test)) or \
              (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and _is_testing_assert(n.value))
        if hit:
            lines.update(range(n.lineno, (n.end_lineno or n.lineno) + 1))
    return sorted(lines)


def registry(paths) -> dict[str, list[int]]:
    return {str(p): numeric_lines(p) for p in sorted(set(map(str, paths)))}


if __name__ == "__main__":
    print(json.dumps(registry(sys.argv[1:]), indent=1))
