"""Stage 04 tests: Universal Toolchain Contract (G03, G04, G07, G08)."""
from __future__ import annotations

import json
from pathlib import Path
import stat

from runtime.toolchain_contract import (
    STATUS_DEFECT,
    STATUS_DRIFT,
    STATUS_MISSING,
    STATUS_VERIFIED,
    classify_execution_error,
    evaluate_toolchain_contract,
)


def _make_fake_tool(directory: Path, name: str, script_body: str) -> Path:
    p = directory / name
    p.write_text("#!/usr/bin/env bash\n" + script_body + "\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


def test_stage04_missing_alive2_degrades_to_abstain_without_blocking_z3(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # INT TC-01: an honest fake (sat for the satisfiable probe); an always-unsat fake is now rejected (own control)
    _make_fake_tool(bin_dir, "z3", 'if [ "$1" = "--version" ]; then echo "Z3 version 4.13.0"; exit 0; fi; if grep -q "(> x 2)"; then echo "sat"; else echo "unsat"; fi')
    report = evaluate_toolchain_contract(tmp_path, search_dirs=[bin_dir], enforce_manifest_hashes=False)
    assert report["tools"]["z3"]["status"] == STATUS_VERIFIED
    assert report["capabilities"]["smt_z3_verification"]["status"] == "READY"
    assert report["tools"]["alive-tv"]["status"] == STATUS_MISSING
    assert report["capabilities"]["alive2_translation_validation"]["status"] == "ABSTAIN"
    assert report["capabilities"]["alive2_translation_validation"]["domain"] == STATUS_MISSING


def test_stage04_lying_z3_detected_as_toolchain_drift(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_fake_tool(bin_dir, "z3", 'if [ "$1" = "--version" ]; then echo "Z3 version 4.13.0"; exit 0; fi; echo "sat"')
    report = evaluate_toolchain_contract(tmp_path, search_dirs=[bin_dir], enforce_manifest_hashes=False)
    assert report["tools"]["z3"]["status"] == STATUS_DRIFT
    assert "Z3_SELFTEST_FAILED:sat" in report["tools"]["z3"]["reason"]
    assert report["capabilities"]["smt_z3_verification"]["status"] == "HOLD"


def test_stage04_manifest_version_and_hash_drift_detected(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_fake_tool(bin_dir, "z3", 'if [ "$1" = "--version" ]; then echo "Z3 version 4.13.0"; exit 0; fi; echo "unsat"')
    (tmp_path / "DISTRIBUTION.json").write_text(
        json.dumps({"version": "2.4.0", "system_tools": {"z3": {"sha256": "0" * 64}}}),
        encoding="utf-8",
    )
    report = evaluate_toolchain_contract(tmp_path, search_dirs=[bin_dir], enforce_manifest_hashes=True)
    assert report["manifest"]["status"] == STATUS_DRIFT
    assert "DISTRIBUTION_VERSION_MISMATCH" in report["manifest"]["code"]
    assert report["tools"]["z3"]["status"] == STATUS_DRIFT
    assert "SHA256_MISMATCH:z3" in report["tools"]["z3"]["reason"]


def test_stage04_error_domain_separation_and_native_probe():
    native = evaluate_toolchain_contract(enforce_manifest_hashes=False)
    for tname in ("z3", "clang", "llc", "mlir-opt", "mlir-translate", "llvm-mca", "llvm-objdump", "rustc", "cargo", "lean", "lake", "alive-tv"):
        assert native["tools"][tname]["status"] == STATUS_VERIFIED, native["tools"][tname]
    for cname, cval in native["capabilities"].items():
        assert cval["status"] == "READY", (cname, cval)

    assert classify_execution_error("RuntimeError: DISTRIBUTION_VERSION_MISMATCH")["domain"] == STATUS_DRIFT
    assert classify_execution_error("ENV_CHECK_FAILED:ALIVE_TV_MISSING")["domain"] == STATUS_MISSING
    assert classify_execution_error(
        "AssertionError: generated AVX-512 kernel violated ULP bound",
        contract=native,
        required_capability="native_codegen_avx512",
    )["domain"] == STATUS_DEFECT
