"""C-20: pinned cross tools and sysroots, EXACT / COMPAT / RESEARCH semantics.

The EXACT tests build a temporary DISTRIBUTION.json pinned to THIS host's actual digests, so they hold on any host
that has the cross toolchain (the CI installs it); the committed pins are checked statically."""
import copy
import json
import re
from pathlib import Path

import pytest

from runtime import cross_platform as cp
from runtime.build_info import VERSION
from runtime.toolchain_contract import MODE_COMPAT, MODE_EXACT, MODE_RESEARCH, evaluate_toolchain_contract
from runtime.universal_kernel import ComputeKernelSpec
from runtime.hw.contracts import Contract

ROOT = Path(__file__).resolve().parents[1]
DIST = json.loads((ROOT / "DISTRIBUTION.json").read_text())
SHA = re.compile(r"[0-9a-f]{64}")
CROSS = ("aarch64-linux-gnu-gcc", "riscv64-linux-gnu-gcc", "qemu-aarch64", "qemu-riscv64")
CANDS = {"clang": ("clang-22", "clang-21", "clang"), "llvm-objdump": ("llvm-objdump-22", "llvm-objdump-21", "llvm-objdump"),
         "cross_gcc:aarch64-linux-gnu": ("aarch64-linux-gnu-gcc",), "qemu:aarch64-linux-gnu": ("qemu-aarch64",),
         "cross_gcc:riscv64-linux-gnu": ("riscv64-linux-gnu-gcc",), "qemu:riscv64-linux-gnu": ("qemu-riscv64",)}


def test_committed_pins_cover_cross_tools_sysroots_and_dependencies():
    for t in CROSS:
        e = DIST["system_tools"][t]
        assert SHA.fullmatch(e["sha256"]) and e["package"] and e["package_version"] and e["path"].startswith("/")
    for tr in ("aarch64-linux-gnu", "riscv64-linux-gnu"):
        s = DIST["sysroots"][tr]
        assert SHA.fullmatch(s["libm_a_sha256"]) and s["libm_a_members"] and s["packages"]
    for name in ("cvc5", "ml_dtypes", "mpmath", "numpy", "z3-solver"):
        d = DIST["verification_python_deps"][name]
        assert SHA.fullmatch(d["sha256"]) and d["version"] in d["wheel"].replace("_", "-").replace("z3-solver", "z3-solver")


def _host_pinned_root(tmp_path: Path, alter: dict | None = None) -> Path:
    """A root whose DISTRIBUTION.json pins every tool and sysroot to this host's actual digests."""
    actual = evaluate_toolchain_contract(mode=MODE_COMPAT)
    cap = actual["capabilities"]["cross_execute_aarch64"]
    if cap["status"] != "READY":
        pytest.fail(f"cross execution not available on this host: {cap['reason']}")   # SKIP would hide it
    d = copy.deepcopy(DIST)
    d["version"] = VERSION                       # a manifest for THIS build (the committed one is 2.4.0, see gate)
    tools = {}
    for logical, cands in CANDS.items():
        for c in cands:
            tools[c] = {"sha256": actual["tools"][logical]["sha256"]}
    d["system_tools"] = tools
    from runtime.numeric_characterization import target_conditions
    d["sysroots"] = {tr: {"libm_a_sha256": target_conditions(tr)["libm_a_sha256"]}
                     for tr in ("aarch64-linux-gnu", "riscv64-linux-gnu")}
    for key, val in (alter or {}).items():
        if key.startswith("sysroot:"):
            d["sysroots"][key.split(":", 1)[1]]["libm_a_sha256"] = val
        else:
            d["system_tools"][key]["sha256"] = val
    (tmp_path / "DISTRIBUTION.json").write_text(json.dumps(d))
    return tmp_path


def test_exact_with_matching_pins_is_ready(tmp_path):
    tc = evaluate_toolchain_contract(root=_host_pinned_root(tmp_path), mode=MODE_EXACT)
    cap = tc["capabilities"]["cross_execute_aarch64"]
    assert cap["status"] == "READY", cap
    prov = cap["provenance"]
    assert prov["sysroot_identity"] == "MATCH" and prov["qemu_identity"] == "MATCH" and prov["cross_gcc_identity"] == "MATCH"


@pytest.mark.parametrize("key,expect", [("aarch64-linux-gnu-gcc", "SHA256_MISMATCH:cross_gcc"),
                                        ("qemu-aarch64", "SHA256_MISMATCH:qemu"),
                                        ("sysroot:aarch64-linux-gnu", "SYSROOT_MISMATCH")])
def test_exact_holds_on_any_altered_pin_and_compat_records_it(tmp_path, key, expect):
    root = _host_pinned_root(tmp_path, {key: "0" * 64})
    ex = evaluate_toolchain_contract(root=root, mode=MODE_EXACT)["capabilities"]["cross_execute_aarch64"]
    assert ex["status"] == "HOLD" and expect in ex["reason"], ex
    co = evaluate_toolchain_contract(root=root, mode=MODE_COMPAT)["capabilities"]["cross_execute_aarch64"]
    assert co["status"] == "READY"
    field = {"aarch64-linux-gnu-gcc": "cross_gcc_identity", "qemu-aarch64": "qemu_identity",
             "sysroot:aarch64-linux-gnu": "sysroot_identity"}[key]
    assert co["provenance"][field] == "MISMATCH"


def test_exact_never_accepts_a_tool_without_pin(tmp_path):
    root = _host_pinned_root(tmp_path)
    d = json.loads((root / "DISTRIBUTION.json").read_text())
    del d["system_tools"]["qemu-aarch64"]
    (root / "DISTRIBUTION.json").write_text(json.dumps(d))
    ex = evaluate_toolchain_contract(root=root, mode=MODE_EXACT)["capabilities"]["cross_execute_aarch64"]
    assert ex["status"] == "HOLD" and "NO_MANIFEST_ENTRY:qemu" in ex["reason"]


def test_exact_holds_when_the_manifest_is_for_another_version(tmp_path):
    root = _host_pinned_root(tmp_path)
    d = json.loads((root / "DISTRIBUTION.json").read_text())
    d["version"] = "0.0.0"
    (root / "DISTRIBUTION.json").write_text(json.dumps(d))
    tc = evaluate_toolchain_contract(root=root, mode=MODE_EXACT)
    assert tc["capabilities"]["cross_execute_aarch64"]["status"] == "HOLD"
    # the clang whose digest matches is rejected for the manifest version (another clang may be rejected first)
    reasons = [r["reason"] for r in tc["tools"]["clang"].get("rejected") or []]
    assert tc["tools"]["clang"]["status"] != "VERIFIED" and any("MANIFEST_NOT_VALID" in r for r in reasons), reasons
    assert evaluate_toolchain_contract(root=root, mode=MODE_COMPAT)["capabilities"]["cross_execute_aarch64"]["status"] == "READY"


def test_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", "EXACT")
    with pytest.raises(ValueError, match="UNKNOWN_TOOLCHAIN_MODE"):
        evaluate_toolchain_contract()


def _spec(op="fma", shape=(64,)):
    # fma float32: the non-libm cross path; the op other cross tests use, vectorized by clang 14 and 18 (CI)
    return ComputeKernelSpec(name=f"c20_{op}", op=op, dtype="float32", shape=shape,
                             contract=Contract("EMPIRICALLY_BOUNDED", eps_ulp=1e-5, reference="scalar_reference",
                                               error_kind="abs"))


def test_cross_path_runs_only_the_contracted_qemu(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "qemu-aarch64"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setenv("SUPEROPT_QEMU_AARCH64", str(fake))      # contract now resolves an unfit qemu
    rep = cp.cross_compile_and_verify_isa(_spec(), tmp_path / "out", target="aarch64_neon")
    assert rep.execution_status == "ABSTAIN" and "TOOLCHAIN_DRIFT" in rep.execution_reason, rep.execution_reason


def test_cross_report_records_the_qemu_identity(tmp_path):
    rep = cp.cross_compile_and_verify_isa(_spec(), tmp_path, target="aarch64_neon")
    assert rep.execution_status == "QEMU_EXECUTED_MATCH" and rep.certifying
    assert SHA.fullmatch(rep.execution_detail["qemu_sha256"])


def test_research_cross_report_carries_no_proof_label(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", MODE_RESEARCH)
    rep = cp.cross_compile_and_verify_isa(_spec(), tmp_path, target="aarch64_neon")
    assert rep.certifying is False and rep.toolchain_mode == MODE_RESEARCH
    assert "PROVEN" not in json.dumps(rep.to_dict()) and "CERTIFIED:" not in json.dumps(rep.to_dict()).replace("UNCERTIFIED:", "")
    assert rep.execution_reason.startswith("RESEARCH_UNCERTIFIED:")


def _proven(dim):
    return {"status": "PROVEN", "eps": 1e-3, "domain": "test", "theorem": "forced by test", "assumptions": []}


def test_research_block_is_never_proven_even_with_a_proven_derivation(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "composite_block_derivation", _proven)
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", MODE_RESEARCH)
    blk = cp.build_certified_transformer_block(16, tmp_path)
    assert blk.composite_contract.mode == "UNVERIFIED"
    assert "RESEARCH_MODE_LAYERS" in blk.composite_derivation["reason"]
    assert all(not r.to_dict()["certified"] for r in blk.layer_artifacts.values())


def test_compat_block_with_the_same_derivation_is_proven(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "composite_block_derivation", _proven)
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", MODE_COMPAT)
    blk = cp.build_certified_transformer_block(16, tmp_path)
    assert blk.composite_contract.mode == "PROVEN_BOUNDED"          # control: the research check is what blocks
