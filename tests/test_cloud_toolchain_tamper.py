"""C-09 TC-01/S07-F06: artifact tamper, contracted cross tools (cross gcc, qemu), cross-execution capability with
sysroot provenance, corrupted manifest / incompatible version, missing capability."""
import json
import shutil
from pathlib import Path

import pytest

import runtime.cross_platform as cp
from runtime import numeric_characterization as ch
from runtime.hw.contracts import Contract
from runtime.toolchain_contract import (MODE_COMPAT, MODE_EXACT, STATUS_DRIFT, STATUS_MISSING, STATUS_VERIFIED,
                                        audit_distribution_manifest, evaluate_toolchain_contract)
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec

C = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
QEMU_A64 = shutil.which("qemu-aarch64")
GCC_A64 = shutil.which("aarch64-linux-gnu-gcc")



@pytest.fixture(autouse=True)
def _hermetic_manifest_selection(monkeypatch):
    """C-29: these tests build their own manifest scenarios; an operator-level SUPEROPT_DISTRIBUTION_MANIFEST
    (OWNER-NATIVE-04 sets one for the machine's own pins) must not override them. Tests of the override set it
    themselves."""
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)

def _spec(op="fma", shape=(64,)):
    return ComputeKernelSpec(name=f"c09_{op}", op=op, dtype="float32", shape=shape, contract=C)


def _inputs(spec):
    return cp._inputs_and_call(spec)[2]


# ---- artifact tamper ----

def _replace(path: Path, data: bytes):
    tmp = path.with_suffix(".tamper")
    tmp.write_bytes(data)
    tmp.replace(path)


def test_tampered_library_is_never_executed(tmp_path):
    res = select_and_build_universal_kernel(_spec(), tmp_path)
    k = res.compiled
    k.run(_inputs(k.spec))                                   # untampered: runs
    so = Path(k.so_path)
    original = so.read_bytes()
    _replace(so, original + b"\0")          # new inode: the already mapped library is not modified under us
    with pytest.raises(RuntimeError, match="TOOLCHAIN_DRIFT:ARTIFACT_TAMPERED"):
        k.run(_inputs(k.spec))
    _replace(so, original)
    k.run(_inputs(k.spec))


def test_swapped_valid_library_is_refused(tmp_path):
    a = select_and_build_universal_kernel(_spec("fma"), tmp_path / "a").compiled
    b = select_and_build_universal_kernel(_spec("elementwise_add"), tmp_path / "b").compiled
    _replace(Path(a.so_path), Path(b.so_path).read_bytes())   # a real, loadable library - but not the certified one
    with pytest.raises(RuntimeError, match="ARTIFACT_TAMPERED"):
        a.run(_inputs(a.spec))


# ---- contracted cross tools ----

def _fake(d: Path, name: str, body: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(0o755)
    return p


def test_cross_tools_are_in_the_contract_with_identity_and_fitness():
    tc = evaluate_toolchain_contract(mode=MODE_COMPAT)
    for t in ("cross_gcc:aarch64-linux-gnu", "cross_gcc:riscv64-linux-gnu", "qemu:aarch64-linux-gnu", "qemu:riscv64-linux-gnu"):
        e = tc["tools"][t]
        assert e["status"] in (STATUS_VERIFIED, STATUS_MISSING, STATUS_DRIFT)
        if e["status"] == STATUS_VERIFIED:
            assert len(e["sha256"]) == 64 and e["identity"] in ("MATCH", "MISMATCH", "NO_MANIFEST_ENTRY")
            assert set((e["fitness"] or {}).get("checks", {}).values()) == {"PASS"}


def test_qemu_that_runs_nothing_is_unfit(tmp_path, monkeypatch):
    fake = _fake(tmp_path / "bin", "qemu-aarch64", 'if [ "$1" = "--version" ]; then echo "qemu-aarch64 version 9.9"; exit 0; fi; echo "42 1.0"')
    monkeypatch.setenv("SUPEROPT_QEMU_AARCH64", str(fake))
    tc = evaluate_toolchain_contract(mode=MODE_COMPAT)
    e = tc["tools"]["qemu:aarch64-linux-gnu"]
    if tc["tools"]["cross_gcc:aarch64-linux-gnu"]["status"] != STATUS_VERIFIED:
        assert e["status"] in (STATUS_VERIFIED, STATUS_DRIFT)
        assert tc["capabilities"]["cross_execute_aarch64"]["status"] != "READY"
        return
    assert e["status"] == STATUS_DRIFT and "TOOL_UNFIT:user_mode_emulation" in e["reason"]
    assert tc["capabilities"]["cross_execute_aarch64"]["status"] == "HOLD"


def test_cross_gcc_that_cannot_link_libm_is_unfit(tmp_path, monkeypatch):
    fake = _fake(tmp_path / "bin", "aarch64-linux-gnu-gcc", 'if [ "$1" = "--version" ]; then echo "aarch64-linux-gnu-gcc 13"; exit 0; fi; exit 1')
    monkeypatch.setenv("SUPEROPT_CROSS_GCC_AARCH64", str(fake))
    tc = evaluate_toolchain_contract(mode=MODE_COMPAT)
    e = tc["tools"]["cross_gcc:aarch64-linux-gnu"]
    assert e["status"] == STATUS_DRIFT and "TOOL_UNFIT:cross_hosted_link" in e["reason"]
    assert tc["capabilities"]["cross_execute_aarch64"]["status"] != "READY"


def test_exact_mode_without_manifest_entries_holds_cross_execution(monkeypatch):
    # C-30: the premise 'no cross tool is pinned' holds for DISTRIBUTION.json (2.4.0). Since C-24-A the default
    # manifest of version 2.5.0 is DISTRIBUTION-2.5.0.json, which DOES pin the cross tools, so the premise is made
    # explicit here instead of depending on which manifest the selector finds.
    monkeypatch.setenv("SUPEROPT_DISTRIBUTION_MANIFEST", "DISTRIBUTION.json")
    tc = evaluate_toolchain_contract(mode=MODE_EXACT)
    assert tc["manifest"]["manifest_file"] == "DISTRIBUTION.json"
    cap = tc["capabilities"]["cross_execute_aarch64"]
    assert cap["status"] != "READY"                          # no cross tool is pinned in DISTRIBUTION.json


def test_exact_mode_with_pinned_cross_tools_is_ready_only_if_every_pin_verifies(monkeypatch):
    """C-30 counterpart for the 2.5.0 manifest: READY in EXACT mode only with every pinned tool VERIFIED."""
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)
    tc = evaluate_toolchain_contract(mode=MODE_EXACT)
    assert tc["manifest"]["manifest_file"] == "DISTRIBUTION-2.5.0.json"
    assert tc["manifest"]["release_status"] == "PREPARED_NOT_RELEASED"
    cap = tc["capabilities"]["cross_execute_aarch64"]
    assert cap["tools"], cap
    if cap["status"] == "READY":
        assert all(tc["tools"][t]["status"] == "VERIFIED" for t in cap["tools"]), cap
    else:
        assert cap["reason"] and any(tc["tools"][t]["status"] != "VERIFIED" for t in cap["tools"]), cap


def test_sysroot_missing_is_visible_in_the_contract(monkeypatch):
    monkeypatch.setattr(ch, "target_conditions", lambda triple: None)
    cap = evaluate_toolchain_contract(mode=MODE_COMPAT)["capabilities"]["cross_execute_aarch64"]
    assert cap["status"] != "READY"
    if cap["reason"].startswith("ENV_MISSING:SYSROOT"):
        assert cap["reason"] == "ENV_MISSING:SYSROOT_MISSING:aarch64-linux-gnu"


def test_ready_capability_records_sysroot_and_qemu_provenance():
    cap = evaluate_toolchain_contract(mode=MODE_COMPAT)["capabilities"]["cross_execute_aarch64"]
    if cap["status"] != "READY":
        assert cap["status"] in ("ABSTAIN", "HOLD") and cap["reason"]
        return
    p = cap["provenance"]
    assert len(p["sysroot_libm_a_sha256"]) == 64 and p["sysroot_libm_a_members"]
    assert len(p["qemu"]["sha256"]) == 64 and "qemu" in p["qemu"]["banner"].lower()
    assert p["execution"] == "QEMU_EMULATED"


def test_hosted_path_obeys_the_capability(tmp_path, monkeypatch):
    real = cp.evaluate_toolchain_contract

    def no_exec(*a, **k):
        tc = real(*a, **k)
        tc["capabilities"]["cross_execute_aarch64"] = {"status": "HOLD", "domain": STATUS_DRIFT,
                                                       "reason": "TOOLCHAIN_DRIFT:TEST_INJECTED", "tools": []}
        return tc
    monkeypatch.setattr(cp, "evaluate_toolchain_contract", no_exec)
    rep = cp.cross_compile_and_verify_isa(_spec("rmsnorm", (18,)), tmp_path, target="aarch64_neon")
    assert rep.execution_status == "ABSTAIN"
    if QEMU_A64 and GCC_A64 and ch.target_conditions("aarch64-linux-gnu"):
        assert rep.execution_reason == "TOOLCHAIN_DRIFT:TEST_INJECTED"


def test_hosted_run_records_tool_provenance(tmp_path):
    rep = cp.cross_compile_and_verify_isa(_spec("rmsnorm", (18,)), tmp_path, target="aarch64_neon")
    if rep.execution_status != "QEMU_EXECUTED_MATCH":
        assert rep.execution_status == "ABSTAIN"
        return
    p = rep.execution_detail["tool_provenance"]
    assert len(p["cross_gcc"]["sha256"]) == 64 and len(p["qemu"]["sha256"]) == 64


# ---- manifest ----

def test_corrupted_manifest_is_drift(tmp_path):
    (tmp_path / "DISTRIBUTION.json").write_text("{not json")
    m = audit_distribution_manifest(tmp_path)
    assert m["status"] == STATUS_DRIFT and "DISTRIBUTION_MANIFEST_CORRUPT" in m["code"]


def test_incompatible_manifest_version_is_drift(tmp_path):
    (tmp_path / "DISTRIBUTION.json").write_text(json.dumps({"version": "0.0.0-incompatible", "system_tools": {}}))
    m = audit_distribution_manifest(tmp_path)
    assert m["status"] == STATUS_DRIFT and "DISTRIBUTION_VERSION_MISMATCH:0.0.0-incompatible" in m["code"]


def test_missing_manifest_is_env_missing(tmp_path):
    assert audit_distribution_manifest(tmp_path)["code"] == "ENV_MISSING:DISTRIBUTION_MANIFEST_MISSING"
