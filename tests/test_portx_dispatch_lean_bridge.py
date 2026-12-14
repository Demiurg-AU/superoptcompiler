"""PORT-X2: the Python contract order equals the Lean-verified model on an exhaustive domain.

Lean proves sat is reflexive/transitive and the selection rule sound for ALL contracts
(lean/SuperOpt/DispatchContract.lean). This test ties runtime.hw.contracts.satisfies to
that model on every pair of a 19-contract domain (361 pairs), so a divergence in either
implementation fails the build.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from runtime.hw.contracts import Contract, satisfies

ROOT = Path(__file__).resolve().parents[1]

MODE = {"cross": "BIT_EXACT@cross", "backend": "BIT_EXACT@backend", "proven": "PROVEN_BOUNDED",
        "estimated": "ESTIMATED_BOUNDED", "unverified": "UNVERIFIED", "unresolved": "CONTRACT_UNRESOLVED"}


def py_domain():
    b = lambda i: f"b{i}"  # noqa: E731
    dom = [Contract(MODE["cross"], frozenset(map(b, s))) for s in ([0, 1], [0, 2], [1, 2], [0, 1, 2])]
    dom += [Contract(MODE["backend"]), Contract(MODE["unverified"]), Contract(MODE["unresolved"])]
    for m in ("proven", "estimated"):
        for e in (0, 1, 2):
            for r in (0, 1):
                dom.append(Contract(MODE[m], eps_ulp=float(e), reference=b(r)))
    return dom


@pytest.fixture(scope="module")
def lean_table(tmp_path_factory):
    lake = shutil.which("lake")
    if not lake or not shutil.which("lean"):
        pytest.skip("lake/lean not installed (gate counts this SKIP as not passed)")
    build = subprocess.run([lake, "build", "SuperOpt.DispatchContract"], cwd=ROOT, capture_output=True, text=True)
    assert build.returncode == 0, build.stdout + build.stderr
    f = tmp_path_factory.mktemp("lean") / "Table.lean"
    f.write_text("import SuperOpt.DispatchContract\n#eval IO.println SuperOpt.Dispatch.satTable\n")
    out = subprocess.run([lake, "env", "lean", str(f)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    rows = [r for r in out.stdout.strip().splitlines() if set(r) <= {"0", "1"} and r]
    return rows


def test_domain_sizes_match(lean_table):
    assert len(lean_table) == len(py_domain()) == 19 and all(len(r) == 19 for r in lean_table)


def test_python_satisfies_equals_lean_model_on_all_pairs(lean_table):
    dom = py_domain()
    diff = [(i, j) for i, h in enumerate(dom) for j, w in enumerate(dom)
            if satisfies(h, w)[0] != (lean_table[i][j] == "1")]
    assert not diff, diff[:10]


def test_python_order_is_preorder_on_domain():
    """Redundant with the Lean theorems, but cheap and catches drift between runs."""
    dom = py_domain()
    s = {(i, j): satisfies(h, w)[0] for i, h in enumerate(dom) for j, w in enumerate(dom)}
    for i, c in enumerate(dom):
        if c.mode != "CONTRACT_UNRESOLVED":
            assert s[i, i]
    n = len(dom)
    bad = [(a, b, c) for a in range(n) for b in range(n) for c in range(n)
           if s[a, b] and s[b, c] and not s[a, c]]
    assert not bad, bad[:5]
