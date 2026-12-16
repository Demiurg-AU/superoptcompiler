"""C-24: prepared DISTRIBUTION-2.5.0.json — selection, pins, modes; never a release; 2.4.0 untouched."""
import copy
import os
import sys
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from runtime.build_info import VERSION
from runtime.toolchain_contract import (MODE_COMPAT, MODE_EXACT, MODE_RESEARCH, evaluate_toolchain_contract,
                                        manifest_path_for)

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "DISTRIBUTION-2.5.0.json").read_text())
SHA = re.compile(r"[0-9a-f]{64}")
DIST240_SHA = "2ce907e6f01bfc573cbe9a4a7341dfa28c06cf2104d8e7fec6e95807be55eb76"



@pytest.fixture(autouse=True)
def _hermetic_manifest_selection(monkeypatch):
    """C-29: these tests build their own manifest scenarios; an operator-level SUPEROPT_DISTRIBUTION_MANIFEST
    (OWNER-NATIVE-04 sets one for the machine's own pins) must not override them. Tests of the override set it
    themselves."""
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)

def test_240_manifest_unchanged_and_250_is_not_a_release():
    assert hashlib.sha256((ROOT / "DISTRIBUTION.json").read_bytes()).hexdigest() == DIST240_SHA
    assert json.loads((ROOT / "DISTRIBUTION.json").read_text())["version"] == "2.4.0"
    assert M["version"] == VERSION == "2.5.0"
    assert M["release_status"] == "PREPARED_NOT_RELEASED" and M["production_release"] == "HOLD"


def test_manifest_records_required_items():
    for t in ("clang", "gcc", "rustc", "cargo", "z3", "qemu-aarch64", "qemu-riscv64", "aarch64-linux-gnu-gcc",
              "riscv64-linux-gnu-gcc", "llvm-objdump"):
        e = M["tools_detail"][t]
        assert e["status"] == "PRESENT" and SHA.fullmatch(e["sha256"]) and e["banner"], t
        assert M["contract_tools"][t]["sha256"] == e["sha256"]
    for t in ("clang-22", "mlir-opt-22", "mlir-translate-22", "llc-22"):
        assert SHA.fullmatch(M["llvm22_isolated"]["tools"][t]["sha256"]), t
    assert any(p.startswith("mlir-22-tools 1:22.") for p in M["llvm22_isolated"]["packages"])
    assert SHA.fullmatch(M["host_libm"]["libm_sha256"]) and M["host_libm"]["packages"]
    for tri in ("aarch64-linux-gnu", "riscv64-linux-gnu"):
        assert SHA.fullmatch(M["sysroots"][tri]["libm_a_sha256"])
    for d in ("cvc5", "z3-solver", "numpy", "mpmath", "ml_dtypes"):
        assert SHA.fullmatch(M["verification_python_deps"][d]["sha256"])
    assert set(M["architectures"]) == {"x86_64", "aarch64", "riscv64"}


def test_absent_tools_are_absent_never_pinned():
    for t in M["absent_on_this_host"]:
        assert M["tools_detail"][t] == {"status": "ABSENT"} and t not in M["contract_tools"]
    assert {"lean", "lake", "alive-tv"} <= set(M["absent_on_this_host"])


def test_versioned_manifest_is_selected_and_reported():
    assert manifest_path_for(ROOT).name == "DISTRIBUTION-2.5.0.json"
    tc = evaluate_toolchain_contract(mode=MODE_COMPAT)
    assert tc["manifest"]["manifest_file"] == "DISTRIBUTION-2.5.0.json"
    assert tc["manifest"]["release_status"] == "PREPARED_NOT_RELEASED"


def test_fallback_to_the_unversioned_manifest(tmp_path):
    shutil.copy(ROOT / "DISTRIBUTION.json", tmp_path / "DISTRIBUTION.json")
    assert manifest_path_for(tmp_path).name == "DISTRIBUTION.json"


def test_exact_verifies_exactly_the_tools_matching_their_pin():
    """Host-independent: on any host, a tool is VERIFIED in EXACT iff its digest equals its 2.5.0 pin."""
    ex = evaluate_toolchain_contract(mode=MODE_EXACT)
    co = evaluate_toolchain_contract(mode=MODE_COMPAT)
    for name, t in co["tools"].items():
        if t["status"] != "VERIFIED":
            assert ex["tools"][name]["status"] != "VERIFIED", name
            continue
        if t["identity"] == "MATCH":
            assert ex["tools"][name]["status"] == "VERIFIED", name
        elif ex["tools"][name]["status"] == "VERIFIED":
            # C22-NR (CI run 49686615275): COMPAT takes the first fit candidate; EXACT skips a mismatching one and
            # may verify a LATER candidate (e.g. /usr/lib/llvm-18/bin/ld.lld after /usr/bin/ld.lld). Allowed only if
            # that candidate's digest is the pin.
            e = ex["tools"][name]
            assert e["identity"] == "MATCH" and e["sha256"] == e["manifest_expected_sha256"], (name, e)
            assert e["resolved_path"] != t["resolved_path"], (name, e["resolved_path"])


def test_altered_pin_holds_in_exact(tmp_path):
    m = copy.deepcopy(M)
    m["system_tools"]["z3"]["sha256"] = "0" * 64
    m["contract_tools"]["z3"]["sha256"] = "0" * 64
    (tmp_path / f"DISTRIBUTION-{VERSION}.json").write_text(json.dumps(m))
    ex = evaluate_toolchain_contract(root=tmp_path, mode=MODE_EXACT)
    assert ex["tools"]["z3"]["status"] != "VERIFIED"
    assert ex["capabilities"]["smt_z3_verification"]["status"] != "READY"
    co = evaluate_toolchain_contract(root=tmp_path, mode=MODE_COMPAT)
    if co["tools"]["z3"]["status"] == "VERIFIED":
        assert co["tools"]["z3"]["identity"] == "MISMATCH"


def test_research_is_not_certifying_with_the_prepared_manifest():
    assert evaluate_toolchain_contract(mode=MODE_RESEARCH)["certifying"] is False


def test_legacy_inventory_is_exactly_system_tools_and_fails_closed_for_absent():
    from runtime.build_info import SYSTEM_TOOLS
    assert set(M["system_tools"]) == SYSTEM_TOOLS
    for k, v in M["system_tools"].items():
        assert ("sha256" in v and SHA.fullmatch(v["sha256"])) or v == {"status": "ABSENT"}, k
    for key, rel in (("alive2_sha256", "toolchain/alive-tv"), ("egraph_sha256", "engine/egraph/target/release/superopt-egraph")):
        assert (M[key] is None) == (M["asset_status"][rel] == "ABSENT")


# ---- C-24-B: every field a runtime consumer reads, and every field of the 2.4.0 manifest, exists in 2.5.0 ----
def test_250_has_every_field_the_240_manifest_has():
    old = json.loads((ROOT / "DISTRIBUTION.json").read_text())
    assert set(old) <= set(M), sorted(set(old) - set(M))
    assert M["global_target_110"] == "NOT_PROVEN" and M["source_rebuild"].startswith("NOT_REBUILT")


def test_cli_status_reports_an_existing_source_commit(monkeypatch):
    import subprocess
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)
    from runtime.build_info import provenance
    c = provenance()["source_commit"]
    r = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-t", c], capture_output=True, text=True)
    assert r.stdout.strip() == "commit", c
    t = subprocess.run(["git", "-C", str(ROOT), "rev-parse", c + "^{tree}"], capture_output=True, text=True).stdout.strip()
    assert t == M["source_tree"]
    out = subprocess.run([sys.executable, "-m", "runtime.cli", "status"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and json.loads(out.stdout)["commit"] == c, out.stderr[-300:]


def test_negative_control_manifest_without_source_commit_fails_visibly(tmp_path):
    import subprocess
    m = dict(M)
    del m["source_commit"]
    f = tmp_path / "DISTRIBUTION-2.5.0.json"
    f.write_text(json.dumps(m))
    out = subprocess.run([sys.executable, "-m", "runtime.cli", "status"], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "SUPEROPT_DISTRIBUTION_MANIFEST": str(f)})
    assert out.returncode != 0 or "source_commit" in out.stdout, (out.returncode, out.stdout[-200:])
