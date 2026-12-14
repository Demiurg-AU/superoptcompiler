"""INT TC-01 + S07-F06: functional toolchain check by purpose; identity, hashes and certification modes.

Negative controls: a header-less clang first in the search order (the Lean bundled clang pattern), an
always-unsat z3, a lean that accepts a false proof, a multicall binary reached through a symlink,
EXACT_REPRODUCTION with a hash mismatch / missing manifest entry, and RESEARCH output that must not certify."""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from runtime.hw.contracts import Contract
from runtime.toolchain_contract import (
    MODE_COMPAT,
    MODE_EXACT,
    MODE_RESEARCH,
    STATUS_DRIFT,
    STATUS_VERIFIED,
    evaluate_toolchain_contract,
    toolchain_mode,
)
from runtime.universal_kernel import ComputeKernelSpec, compile_and_certify_kernel

def _fit_clang() -> str | None:
    """A clang that really compiles against system headers, found independently of the code under test.
    (On CI, Lean's bundled header-less clang is first in PATH - the very case TC-01 is about.)"""
    import glob
    import subprocess
    import tempfile
    cands = [os.path.join(d, n) for d in os.environ.get("PATH", "").split(os.pathsep) if d
             for n in ("clang", "clang-18", "clang-17", "clang-16", "clang-15", "clang-14")]
    cands += sorted(glob.glob("/usr/lib/llvm-*/bin/clang"), reverse=True)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "p.c"
        src.write_text("#include <stddef.h>\nint main(void){ return (int)sizeof(size_t) - 8; }\n")
        for c in cands:
            if os.path.isfile(c) and os.access(c, os.X_OK):
                r = subprocess.run([c, str(src), "-o", str(Path(td) / "p")], capture_output=True)
                if r.returncode == 0:
                    return c
    return None


REAL_CLANG = _fit_clang()


def _tool(d: Path, name: str, body: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text("#!/usr/bin/env bash\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


def test_headerless_clang_rejected_and_next_fit_clang_selected(tmp_path):
    assert REAL_CLANG, "needs a working clang"
    bad = _tool(tmp_path / "lean_like", "clang", f'exec {REAL_CLANG} -nostdinc "$@"')
    good_dir = tmp_path / "system"
    good_dir.mkdir()
    (good_dir / "clang").symlink_to(REAL_CLANG)
    r = evaluate_toolchain_contract(tmp_path, search_dirs=[bad.parent, good_dir], mode=MODE_COMPAT)
    c = r["tools"]["clang"]
    assert c["status"] == STATUS_VERIFIED and c["resolved_path"] == str(good_dir / "clang")
    assert c["fitness"]["status"] == "FIT" and c["fitness"]["checks"]["native_compile_link_run"] == "PASS"
    (rej,) = c["rejected"]
    assert rej["path"] == str(bad) and "TOOL_UNFIT:native_compilation" in rej["reason"] and "stddef.h" in rej["reason"]


def test_only_headerless_clang_is_drift_not_verified(tmp_path):
    assert REAL_CLANG
    bad = _tool(tmp_path / "lean_like", "clang", f'exec {REAL_CLANG} -nostdinc "$@"')
    r = evaluate_toolchain_contract(tmp_path, search_dirs=[bad.parent], mode=MODE_COMPAT)
    assert r["tools"]["clang"]["status"] == STATUS_DRIFT
    assert r["capabilities"]["native_codegen_avx512"]["status"] == "HOLD"


def test_cross_object_targets_checked_by_elf_machine(tmp_path):
    assert REAL_CLANG
    d = tmp_path / "system"
    d.mkdir()
    (d / "clang").symlink_to(REAL_CLANG)
    r = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_COMPAT)
    checks = r["tools"]["clang"]["fitness"]["checks"]
    assert set(checks) >= {"cross_object:aarch64-linux-gnu", "cross_object:riscv64-linux-gnu"}
    for t in ("aarch64", "riscv64"):
        cap = r["capabilities"][f"cross_compile_{t}"]
        assert (cap["status"] == "READY") == (checks[f"cross_object:{t}-linux-gnu"] == "PASS")


def test_always_unsat_z3_is_drift(tmp_path):
    d = tmp_path / "bin"
    _tool(d, "z3", 'if [ "$1" = "--version" ]; then echo "Z3 version 4.13.0"; exit 0; fi; echo "unsat"')
    z = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_COMPAT)["tools"]["z3"]
    assert z["status"] == STATUS_DRIFT and "sat_problem" in z["reason"]


def test_lean_accepting_false_proof_is_unfit(tmp_path):
    d = tmp_path / "bin"
    _tool(d, "lean", 'if [ "$1" = "--version" ]; then echo "Lean (version 4.36.0)"; fi; exit 0')
    lean = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_COMPAT)["tools"]["lean"]
    assert lean["status"] == STATUS_DRIFT and "rejects_invalid_proof" in lean["reason"]


def test_multicall_binary_invoked_through_found_path(tmp_path):
    """rustup/clang dispatch on argv[0]; probing the symlink target instead of the found path breaks them."""
    real = _tool(tmp_path / "real", "multi",
                 'n=$(basename "$0"); [ "$n" = z3 ] || exit 9; '
                 'if [ "$1" = "--version" ]; then echo "Z3 version 4.13.0"; exit 0; fi; '
                 'if grep -q "(> x 2)"; then echo sat; else echo unsat; fi')
    d = tmp_path / "bin"
    d.mkdir()
    (d / "z3").symlink_to(real)
    z = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_COMPAT)["tools"]["z3"]
    assert z["status"] == STATUS_VERIFIED and z["resolved_path"] == str(d / "z3")


def _honest_z3(d: Path):
    _tool(d, "z3", 'if [ "$1" = "--version" ]; then echo "Z3 version 4.13.0"; exit 0; fi; '
                   'if grep -q "(> x 2)"; then echo sat; else echo unsat; fi')


def test_exact_reproduction_hash_mismatch_holds(tmp_path):
    d = tmp_path / "bin"
    _honest_z3(d)
    from runtime.build_info import VERSION
    (tmp_path / "DISTRIBUTION.json").write_text(json.dumps({"version": VERSION, "system_tools": {"z3": {"sha256": "0" * 64}}}))
    exact = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_EXACT)
    assert exact["tools"]["z3"]["status"] == STATUS_DRIFT and "SHA256_MISMATCH:z3" in exact["tools"]["z3"]["reason"]
    assert exact["capabilities"]["smt_z3_verification"]["status"] == "HOLD"
    compat = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_COMPAT)
    assert compat["tools"]["z3"]["status"] == STATUS_VERIFIED and compat["tools"]["z3"]["identity"] == "MISMATCH"
    assert compat["mode"] == MODE_COMPAT and compat["certifying"] is True


def test_exact_reproduction_without_manifest_entry_holds(tmp_path):
    d = tmp_path / "bin"
    _honest_z3(d)
    exact = evaluate_toolchain_contract(tmp_path, search_dirs=[d], mode=MODE_EXACT)
    assert exact["tools"]["z3"]["status"] == STATUS_DRIFT and "NO_MANIFEST_ENTRY:z3" in exact["tools"]["z3"]["reason"]


def test_mode_selection(monkeypatch):
    monkeypatch.delenv("SUPEROPT_TOOLCHAIN_MODE", raising=False)
    assert toolchain_mode() == MODE_COMPAT
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", "RESEARCH")
    assert toolchain_mode() == MODE_RESEARCH
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", "WHATEVER")
    with pytest.raises(ValueError, match="UNKNOWN_TOOLCHAIN_MODE"):
        toolchain_mode()


def _spec():
    return ComputeKernelSpec(name="tc01_add", op="elementwise_add", dtype="float64", shape=(33,),
                             contract=Contract("PROVEN_BOUNDED", eps_ulp=1e-12, reference="scalar_reference", error_kind="abs"))


def test_research_mode_kernel_does_not_certify(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", "RESEARCH")
    k = compile_and_certify_kernel(_spec(), tmp_path, profile="scalar_c")
    assert k.research is True and k.certified_contract.mode == "UNVERIFIED" and k.toolchain_mode == MODE_RESEARCH


def test_mode_and_identity_recorded_on_kernel(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPEROPT_TOOLCHAIN_MODE", raising=False)
    k = compile_and_certify_kernel(_spec(), tmp_path, profile="scalar_c")
    assert k.toolchain_mode == MODE_COMPAT and k.research is False
    assert k.toolchain_identity["clang"]["fitness"] == "FIT" and len(k.toolchain_identity["clang"]["sha256"]) == 64
    assert k.toolchain_identity["clang"]["identity"] in ("MATCH", "MISMATCH", "NO_MANIFEST_ENTRY")
