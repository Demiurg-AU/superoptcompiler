"""C-18: the machine-code classifier and verdict rules of llvm22_frontend_check (pure Python, no LLVM needed),
plus the committed LLVM 22 evidence: every MANDATORY contract CONSISTENT, IR and machine fields kept apart."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
import llvm22_frontend_check as lc  # noqa: E402

EVID = ROOT / "evidence/portability/CLOUD2/C-18/llvm22-frontend-check.json"
# llvm-objdump -d --no-show-raw-insn lines: "  addr:\t<mnemonic operands>"
ZMM_FMA = "  1130:\tvfmadd231pd\t%zmm1, %zmm2, %zmm0\n"
ZMM_MOVE = "  1130:\tvmovupd\t(%rdi), %zmm0\n  1136:\tvmovupd\t%zmm0, (%rsi)\n"
SCALAR = "  1130:\tvaddsd\t%xmm1, %xmm0, %xmm0\n  1134:\tvmulsd\t%xmm2, %xmm0, %xmm0\n"
XMM_PACKED = "  1130:\tvmulps\t%xmm1, %xmm0, %xmm0\n" + SCALAR


def test_zmm_arithmetic_is_recognised():
    assert lc.machine_vector(lc.classify(ZMM_FMA)) == "ZMM_VECTOR_ARITH"


def test_scalar_only_listing():
    c = lc.classify(SCALAR)
    assert lc.machine_vector(c) == "SCALAR_ONLY" and c["scalar_vex"] == 2


def test_moves_only_is_data_movement_not_arithmetic():
    assert lc.machine_vector(lc.classify(ZMM_MOVE)) == "VECTOR_DATA_MOVEMENT_ONLY"


def test_field_index_reads_the_mnemonic_not_the_address():
    assert lc.classify("  1130:\tvfmadd231pd\t%zmm1, %zmm2, %zmm0") == {"arith_zmm": 1}


def test_arith_constant_is_not_vector_arithmetic():
    ir = "%c = arith.constant dense<0.0> : vector<8xf64>\n"
    assert not lc.ir_has_vector_arith(ir)
    assert lc.ir_has_vector_arith(ir + "%s = arith.addf %a, %b : vector<8xf64>\n")


def test_mandatory_with_scalar_machine_code_is_contradicted():
    assert lc.verdict("MANDATORY", lc.classify(SCALAR), True) == "CONTRADICTED"
    assert lc.verdict("MANDATORY", lc.classify(ZMM_FMA), True) == "CONSISTENT"


def test_data_movement_satisfies_mandatory_only_without_ir_arithmetic():
    assert lc.verdict("MANDATORY", lc.classify(ZMM_MOVE), False) == "CONSISTENT"
    assert lc.verdict("MANDATORY", lc.classify(ZMM_MOVE), True) == "CONTRADICTED"


def test_compiler_dependent_counts_packed_against_scalar():
    assert lc.verdict("COMPILER_DEPENDENT", lc.classify(XMM_PACKED), False).startswith("VECTORIZED_BY_LLVM:XMM_PACKED_ARITH(1 of 3")
    assert lc.verdict("COMPILER_DEPENDENT", lc.classify(SCALAR), False) == "NOT_VECTORIZED"


def test_committed_evidence_all_built_and_mandatory_consistent():
    rep = json.loads(EVID.read_text())
    rows = rep["rows"]
    assert len(rows) == 30 and all(r["build"] == "OK" and r["symbol_present"] for r in rows.values())
    for name, r in rows.items():
        assert {"ir_vector_arith", "machine", "machine_vector", "verdict"} <= set(r), name
        if r["contract_vector_path"] == "MANDATORY":
            assert r["verdict"] == "CONSISTENT", name
        assert r["verdict"] == lc.verdict(r["contract_vector_path"], r["machine"], r["ir_vector_arith"]), name
    assert rep["execution"].startswith("NONE")
    assert all(t["sha256"] and "22." in (t["version"] or "") for t in rep["provenance"]["tools"].values())


def test_focus_contracts_reported_individually():
    rows = json.loads(EVID.read_text())["rows"]
    for k in ("rope_4d_f64.so", "hadamard_fwht_f64.so", "mxfp4_gemm_f32.so"):
        assert k in rows and rows[k]["machine"] is not None
