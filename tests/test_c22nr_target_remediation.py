"""C22-NATIVE-REMEDIATION-01: versioned ld.lld through the contract, binary64 rmsnorm/softmax target bounds,
per-target exp(double) characterization, separated refusal reasons, STATIC_ISA_ONLY never a success."""
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
import cross_matrix as cm  # noqa: E402

from runtime import cross_platform as cp  # noqa: E402
from runtime import numeric_bounds as nb  # noqa: E402
from runtime import numeric_characterization as ch  # noqa: E402
from runtime.toolchain_contract import evaluate_toolchain_contract  # noqa: E402

EV = ROOT / "evidence/portability/CLOUD3/C22-NR/target-matrix.json"
REAL_LLD = shutil.which("ld.lld") or shutil.which("ld.lld-22") or shutil.which("ld.lld-18")
TRIPLES = ("aarch64-linux-gnu", "riscv64-linux-gnu")


def _real(name):
    p = shutil.which(name)
    assert p, f"{name} missing (required; not a skip)"
    return p


# ---------------- 1. ld.lld through the contract ----------------

def test_only_a_versioned_ld_lld_22_is_found_and_fit(tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    os.symlink(_real("ld.lld"), d / "ld.lld-22")                 # Ubuntu 26.04 + LLVM 22: versioned name only
    os.symlink(evaluate_toolchain_contract()["tools"]["clang"]["resolved_path"], d / "clang")
    tc = evaluate_toolchain_contract(search_dirs=[d])
    t = tc["tools"]["ld.lld"]
    assert t["status"] == "VERIFIED" and t["resolved_path"] == str(d / "ld.lld-22"), t
    assert t["fitness"]["status"] == "FIT" and all(v == "PASS" for v in t["fitness"]["checks"].values())


def test_negative_control_fake_ld_lld_22_is_rejected_and_the_cell_abstains(tmp_path, monkeypatch):
    fake = tmp_path / "ld.lld-22"
    fake.write_text("#!/bin/sh\necho 'GNU ld (GNU Binutils) 2.42'\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("SUPEROPT_LD_LLD", str(fake))
    t = evaluate_toolchain_contract()["tools"]["ld.lld"]
    assert t["status"] != "VERIFIED" and "LLD_IDENTITY_MISMATCH" in t["reason"]
    r = cp.cross_compile_and_verify_isa(cm.spec("elementwise_add", "float32", 3), tmp_path / "w", target="aarch64_neon")
    assert r.execution_status == "ABSTAIN" and "LLD" in r.execution_reason, r.execution_reason


def test_negative_control_lld_banner_without_a_working_linker_is_unfit(tmp_path, monkeypatch):
    fake = tmp_path / "ld.lld-22"
    fake.write_text("#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'LLD 22.1.2 (compatible with GNU linkers)'; exit 0; fi\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("SUPEROPT_LD_LLD", str(fake))
    t = evaluate_toolchain_contract()["tools"]["ld.lld"]
    assert t["status"] != "VERIFIED" and "TOOL_UNFIT" in t["reason"], t


# ---------------- 2/3. binary64 derivations ----------------

@pytest.mark.parametrize("n", [1, 2, 17, 130, 1031])
def test_binary64_factor_bounds_independently_checked(n):
    assert nb.z3_check_rmsnorm_f64_factor(n)["status"] == "UNSAT"
    assert nb.z3_check_softmax_f64_factor(n)["status"] == "UNSAT"


def test_bounds_are_not_smaller_than_what_the_arithmetic_can_produce():
    # sum of n squares can carry a relative error of order (n-1)u; sqrt halves it; 3 more roundings follow
    for n in (2, 17, 1031):
        r = nb.rmsnorm_f64_bound(n)
        assert r["rho"] >= nb.gamma(n, nb.U64) / 2 + 3 * nb.U64
        s = nb.softmax_f64_bound(n)
        assert s["rel_kernel"] >= nb.gamma(n - 1, nb.U64) + 2 * nb.U64


def test_softmax_binary64_is_conditional_and_rmsnorm_binary64_is_proven_with_checked_preconditions():
    s, why = cp.target_bound_or_refusal(cm.spec("softmax", "float64", 33), "aarch64-linux-gnu")
    assert why is None and s["basis"] == "BOUND_CONDITIONAL:A-EXP64" and "A-EXP64" in s["assumptions"][0]
    r, why = cp.target_bound_or_refusal(cm.spec("rmsnorm", "float64", 33), "aarch64-linux-gnu")
    assert why is None and r["basis"] == "PROVEN_DERIVATION" and r["requires"] == ["HARDWARE_SQRT"]


def test_negative_control_perturbed_binary64_rmsnorm_is_a_mismatch(tmp_path, monkeypatch):
    real = cp.emit_portable_c_kernel

    def bad(spec, symbol="k"):
        return real(spec, symbol=symbol).replace("out[i] = a[i] * scale * w[i];", "out[i] = a[i] * scale * w[i] * 1.000000001;")
    monkeypatch.setattr(cp, "emit_portable_c_kernel", bad)
    with pytest.raises(AssertionError, match="CROSS_TARGET_EXECUTION_MISMATCH"):
        cp.cross_compile_and_verify_isa(cm.spec("rmsnorm", "float64", 33), tmp_path, target="riscv64_rvv")


def test_negative_control_software_sqrt_is_not_accepted_as_hardware(tmp_path):
    (tmp_path / "m.c").write_text(
        "#include <stdio.h>\ndouble sqrt(double x){ double r = x > 1 ? x : 1; for (int i = 0; i < 60; ++i) r = 0.5 * (r + x / r); return r; }\n"
        "int main(int c, char **v){ printf(\"%a\\n\", sqrt(c * 2.0)); return 0; }\n")
    od = evaluate_toolchain_contract()["tools"]["llvm-objdump"]["resolved_path"]
    for tri in TRIPLES:
        e = tmp_path / f"e-{tri}"
        subprocess.run([_real(f"{tri}-gcc"), "-O1", "-static", str(tmp_path / "m.c"), "-o", str(e), "-lm"], check=True)
        ok, why = cp.hardware_sqrt_reached(e, tri, od)
        assert not ok and ("FP_ARITHMETIC" in why or "NO_HARDWARE" in why), (tri, why)


# ---------------- 4. per-target characterization, never the host ----------------

@pytest.mark.parametrize("tri", TRIPLES)
def test_each_target_has_its_own_exp_double_characterization_with_a_receipt(tri):
    c = ch.load_target("exp_rel_f64", tri)
    assert c is not None and c["triple"] == tri and c["conditions"]["triple"] == tri
    assert c["execution"].startswith("QEMU_EMULATED") and c["inputs"] >= 135169
    assert c["assumption_A_EXP64"]["status"] == "PLAUSIBLE_UNVERIFIED"
    assert c["max_rel_error_upper"] <= 2.0 ** -52


def test_negative_control_target_characterization_missing_host_present(monkeypatch):
    real = ch.load_target
    monkeypatch.setattr(ch, "load_target", lambda k, t: None if k == "exp_rel_f64" else real(k, t))
    monkeypatch.setattr(ch, "load", lambda *a, **k: {"max_rel_error": 1e-17, "conditions": {}})   # a host one exists
    b, why = cp.target_bound_or_refusal(cm.spec("softmax", "float64", 33), "aarch64-linux-gnu")
    assert b is None and why == "TARGET_LIBM_UNCHARACTERIZED"


def test_negative_control_characterization_of_other_target_conditions_is_refused(monkeypatch):
    real = ch.target_conditions
    monkeypatch.setattr(ch, "target_conditions",
                        lambda tri: (lambda c: c and dict(c, libm_a_sha256="0" * 64))(real(tri)))
    assert ch.load_target("exp_rel_f64", "aarch64-linux-gnu") is None
    b, why = cp.target_bound_or_refusal(cm.spec("softmax", "float64", 33), "aarch64-linux-gnu")
    assert b is None and why == "TARGET_LIBM_UNCHARACTERIZED"


def test_conditions_comparison_alone_refuses_a_foreign_characterization(monkeypatch):
    """Second layer, isolated: the file name key and the receipt are made to look valid; the recorded conditions
    (other libm) must still refuse it."""
    from runtime.numeric_characterization import provenance
    real_cond, real_key = ch.target_conditions, ch.target_key
    good = real_key(real_cond("aarch64-linux-gnu"))
    monkeypatch.setattr(ch, "target_conditions", lambda tri: dict(real_cond(tri), libm_a_sha256="0" * 64))
    monkeypatch.setattr(ch, "target_key", lambda c: good)
    monkeypatch.setattr(provenance, "check", lambda f, d: (True, "OK"))
    assert ch.load_target("exp_rel_f64", "aarch64-linux-gnu") is None


def test_negative_control_falsified_a_exp64_refuses_the_bound(monkeypatch):
    real = ch.load_target
    monkeypatch.setattr(ch, "load_target",
                        lambda k, t: dict(real(k, t), max_rel_error_upper=1e-15) if k == "exp_rel_f64" else real(k, t))
    b, why = cp.target_bound_or_refusal(cm.spec("softmax", "float64", 33), "aarch64-linux-gnu")
    assert b is None and why == "TARGET_BOUND_NOT_DERIVED"


# ---------------- 5. separated reasons ----------------

def test_reasons_are_separated():
    from types import SimpleNamespace as S
    # ComputeKernelSpec itself refuses float16; the target layer is checked with a plain record of the same fields
    assert cp.target_bound_or_refusal(S(op="rmsnorm", dtype="float16", shape=(8,), metadata={}), "aarch64-linux-gnu") \
        == (None, "TARGET_DTYPE_UNSUPPORTED")
    assert cp.target_bound_or_refusal(S(op="rmsnorm", dtype="float64", shape=(8,), metadata={"eps": 1e-5}),
                                      "aarch64-linux-gnu") == (None, "TARGET_BOUND_NOT_DERIVED")
    assert cp.target_bound_or_refusal(S(op="gelu", dtype="float64", shape=(8,), metadata={}), "aarch64-linux-gnu") \
        == (None, "TARGET_BOUND_NOT_DERIVED")
    assert cp.target_bound_or_refusal(S(op="softmax", dtype="float64", shape=(8,), metadata={}), "x86_64-pc-none") \
        == (None, "TARGET_LIBM_UNCHARACTERIZED")


# ---------------- 6. STATIC_ISA_ONLY is never a success ----------------

def test_static_isa_only_is_not_executed_never_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "target_bound_or_refusal", lambda s, t: (None, "TARGET_BOUND_NOT_DERIVED"))
    c = cm.cross_cell("rmsnorm", "float64", 8, "aarch64_neon", tmp_path)
    assert c["class"] == "STATIC_ISA_ONLY" and c["status"] == "NOT_EXECUTED"
    assert "TARGET_BOUND_NOT_DERIVED" in c["reason"] and c["execution_status"] == "ABSTAIN"


# ---------------- 8/9. evidence ----------------

def test_target_matrix_evidence_280_of_280_with_bases_and_c22_untouched():
    rep = json.loads(EV.read_text())
    cells = rep["cells"]
    assert len(cells) == 280 and rep["summary"]["QEMU_EXECUTED_MATCH"] == 280 and rep["summary"]["fail"] == 0
    for c in cells:
        assert c["class"] == "QEMU_EMULATED" and c["status"] == "PASS" and c["max_abs_error"] <= c["bound"], c
        assert c["bound_basis"] == ("BOUND_CONDITIONAL:A-EXP64" if c["op"] == "softmax" else "PROVEN_DERIVATION"), c
        if c["op"] == "rmsnorm" and c["dtype"] == "float64":
            assert c["preconditions"]["sqrt"].startswith("HARDWARE_SQRT") and c["preconditions"]["reference"]["kind"] == "ENCLOSURE"
    assert rep["summary"]["by_basis"] == {"PROVEN_DERIVATION": 224, "BOUND_CONDITIONAL:A-EXP64": 56}
    old = json.loads((ROOT / "evidence/portability/CLOUD2/C-22/cross-matrix.json").read_text())
    st = [c for c in old["cells"] if c["class"] == "STATIC_ISA_ONLY"]
    assert len(st) == 56 and all(c["status"] == "PASS" for c in st)     # historical record kept as it was written
