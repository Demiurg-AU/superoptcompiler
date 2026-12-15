"""C-07 F16: generator contracts for frontend/*_avx512 derived from the emitted MLIR before execution."""
import glob
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
import frontend_contracts as fc  # noqa: E402
import isa_expectation as _ie  # noqa: E402
from isa_expectation import FRONTEND_CONTRACTS, call_expectation, frontend_condition  # noqa: E402

_texp = _ie.test_expectation
BY = {c["match"]: c for c in FRONTEND_CONTRACTS}


def _ev(lib, sizes, sym=None, n=None):
    c = BY[lib]
    return {"event": "call", "lib": f"/build/{lib}", "symbol": sym or c["symbol"],
            "descriptors": [{"sizes": s, "strides": [1] * len(s), "offset": 0, "aligned": 4096} for s in sizes],
            "elements": {"written_max": n or max(1, max((int(__import__("math").prod(s)) for s in sizes), default=1)),
                         "written_itemsize": 8}}


def test_every_avx512_builder_has_a_contract():
    built = set()
    for f in glob.glob(str(ROOT / "frontend" / "*_avx512.py")):
        m = importlib.import_module("frontend." + os.path.basename(f)[:-3])
        built |= {n for n, fn in inspect.getmembers(m, inspect.isfunction)
                  if n.startswith("build_verified_") and fn.__module__ == m.__name__}
    assert built and built <= {b for _, b, *_ in fc.TABLE}, built - {b for _, b, *_ in fc.TABLE}


def test_contracts_are_not_stale():
    """Re-emitting every generator reproduces the frozen contract (incl. IR sha256)."""
    assert fc.main(["x", "check"]) == 0


def test_all_axes_present():
    for c in FRONTEND_CONTRACTS:
        for k in ("element_types", "vector_shapes", "vector_bytes", "isa", "vector_condition", "tail", "degenerate",
                  "alignment", "numeric_mode", "vector_path", "ir_sha256", "symbol"):
            assert k in c, (c["match"], k)
        assert c["isa"]["target"] != ["UNSPECIFIED"], c["match"]


@pytest.mark.parametrize("lib", ["rope_4d_f64.so", "hadamard_fwht_f64.so", "mxfp4_gemm_f32.so"])
def test_scalar_ir_never_promises_vector_isa(lib):
    """Named *_avx512 but the emitted IR has no vector ops and llc runs no loop vectorizer."""
    c = BY[lib]
    assert c["vector_path"] == "COMPILER_DEPENDENT" and not c["vector_shapes"]
    assert call_expectation(_ev(lib, [[64, 64]] * len(c["memrefs"])))["isa_expectation"] == "OPTIONAL"


def test_axis_condition_not_total_elements():
    lib = "fused_rmsnorm_f64.so"                         # vector loop over X axis 1, 8 lanes
    assert call_expectation(_ev(lib, [[4, 8], [8], [4, 8]]))["isa_expectation"] == "REQUIRED"
    r = call_expectation(_ev(lib, [[64, 7], [7], [64, 7]]))   # 448 elements, but the axis is 7 < 8
    assert r["isa_expectation"] == "OPTIONAL" and "< 8" in r["condition"]


def test_gemm_needs_both_axes():
    lib = "gemm.so"                                      # C rows >= 4 and C cols >= 16
    ok = [[4, 3], [3, 16], [4, 16]]
    assert call_expectation(_ev(lib, ok))["isa_expectation"] == "REQUIRED"
    assert call_expectation(_ev(lib, [[3, 3], [3, 16], [3, 16]]))["isa_expectation"] == "OPTIONAL"
    assert call_expectation(_ev(lib, [[4, 3], [3, 15], [4, 15]]))["isa_expectation"] == "OPTIONAL"


def test_degenerate_size_never_required():
    r = call_expectation(_ev("fused_rmsnorm_f64.so", [[0, 8], [8], [0, 8]]))
    assert r["isa_expectation"] == "OPTIONAL" and r["condition"].startswith("degenerate")


@pytest.mark.parametrize("lib", ["tree_attn.so", "paged_kv.so", "gemm_packed8x16.so", "pool2d_max.so"])
def test_guarded_or_unresolved_never_required(lib):
    c = BY[lib]
    assert c["vector_path"] == "OPTIONAL_GUARDED"
    big = [[16] * len(m["type"].split("x")[:-1] or [1]) for m in c["memrefs"]]
    assert call_expectation(_ev(lib, big))["isa_expectation"] == "OPTIONAL"


def test_symbol_mismatch_gives_no_contract():
    r = call_expectation(_ev("gemm.so", [[4, 3], [3, 16], [4, 16]], sym="some_other_kernel"))
    assert r["isa_expectation"] == "UNKNOWN"


def test_missing_descriptors_not_evaluable():
    held, why = frontend_condition(BY["gemm.so"], None)
    assert held is None and "descriptors" in why


def test_required_but_not_executed_fails():
    ev = _ev("fused_rmsnorm_f64.so", [[4, 8], [8], [4, 8]])
    assert _texp([ev], executed=False)["I_EXPECTATION"] == "FAIL"
    assert _texp([ev], executed=True)["I_EXPECTATION"] == "PASS"


# ---- pure derivation controls ----

IR_GUARD = """func.func @k(%X: memref<?xf64>) {
  %c8 = arith.constant 8 : index
  %c0 = arith.constant 0 : index
  %N = memref.dim %X, %c0 : memref<?xf64>
  %r = arith.remui %N, %c8 : index
  scf.if %p { %v = vector.load %X[%c0] : memref<?xf64>, vector<8xf64> }
}"""
IR_COMPUTED = """func.func @k(%X: memref<?xf64>) {
  %c8 = arith.constant 8 : index
  %c0 = arith.constant 0 : index
  %N = memref.dim %X, %c0 : memref<?xf64>
  %M = arith.muli %N, %N : index
  %r = arith.remui %M, %c8 : index
  %v = vector.load %X[%c0] : memref<?xf64>, vector<8xf64>
}"""


def test_derive_guard_and_unresolved():
    g = fc.derive(IR_GUARD)
    assert g["guarded"] and g["vector_path"] == "OPTIONAL_GUARDED"
    u = fc.derive(IR_COMPUTED)
    assert u["condition_status"] == "UNRESOLVED" and u["vector_path"] == "OPTIONAL_GUARDED"
    ok = fc.derive(IR_GUARD.replace("scf.if %p { ", "").replace(" }\n}", "\n}"))
    assert ok["vector_path"] == "MANDATORY" and ok["vector_condition"] == [{"memref": 0, "arg": "%X", "axis": 0, "min": 8}]


def test_frozen_file_is_json_with_count():
    d = json.loads((ROOT / "scripts/portability/witness/frontend_contracts.json").read_text())
    assert len(d["contracts"]) == len(fc.TABLE)


def test_derive_scalar_ir_is_compiler_dependent():
    ir = """func.func @k(%X: memref<?xf64>) {
  %c0 = arith.constant 0 : index
  %x = memref.load %X[%c0] : memref<?xf64>
}"""
    assert fc.derive(ir)["vector_path"] == "COMPILER_DEPENDENT"
