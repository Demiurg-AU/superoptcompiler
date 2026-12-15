"""C-24-A (P0): one manifest selector for the old circuit (build_info/compiler/scalar_session) and the new one
(toolchain_contract). Version, inventory and digest checks are unchanged."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from runtime import build_info as B
from runtime.build_info import SYSTEM_TOOLS, VERSION, distribution_manifest_path, provenance, verify_system_tools
from runtime.toolchain_contract import audit_distribution_manifest, manifest_path_for

ROOT = Path(__file__).resolve().parents[1]



@pytest.fixture(autouse=True)
def _hermetic_manifest_selection(monkeypatch):
    """C-29: these tests build their own manifest scenarios; an operator-level SUPEROPT_DISTRIBUTION_MANIFEST
    (OWNER-NATIVE-04 sets one for the machine's own pins) must not override them. Tests of the override set it
    themselves."""
    monkeypatch.delenv("SUPEROPT_DISTRIBUTION_MANIFEST", raising=False)

def _write(root: Path, name: str, version: str, tools=None):
    d = {"version": version, "system_tools": tools if tools is not None else {}}
    (root / name).write_text(json.dumps(d))
    return d


def test_every_runtime_consumer_goes_through_the_selector():
    offenders = []
    for p in (ROOT / "runtime").rglob("*.py"):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if re.search(r"""['"]DISTRIBUTION\.json['"]""", line) and "distribution_manifest_path" not in line:
                if p.name == "build_info.py" and "Path(root) / \"DISTRIBUTION.json\"" in line:
                    continue                                            # the selector's own fallback
                offenders.append(f"{p.relative_to(ROOT)}:{i}")
    assert offenders == []


def test_old_and_new_circuits_select_the_same_file(tmp_path):
    _write(tmp_path, "DISTRIBUTION.json", "2.4.0")
    assert distribution_manifest_path(tmp_path) == manifest_path_for(tmp_path) == tmp_path / "DISTRIBUTION.json"
    _write(tmp_path, f"DISTRIBUTION-{VERSION}.json", VERSION)
    assert distribution_manifest_path(tmp_path) == manifest_path_for(tmp_path) == tmp_path / f"DISTRIBUTION-{VERSION}.json"
    assert provenance(tmp_path)["version"] == VERSION
    assert audit_distribution_manifest(tmp_path)["status"] == "VERIFIED"


def test_the_owner_report_cause_reproduces_without_a_versioned_manifest(tmp_path):
    """The 1823105 cause: only a 2.4.0 manifest -> DISTRIBUTION_VERSION_MISMATCH (kept, not hidden)."""
    _write(tmp_path, "DISTRIBUTION.json", "2.4.0")
    with pytest.raises(RuntimeError, match="^DISTRIBUTION_VERSION_MISMATCH$"):
        provenance(tmp_path)
    with pytest.raises(RuntimeError, match="DISTRIBUTION_VERSION_MISMATCH"):
        verify_system_tools(tmp_path)


def test_versioned_file_with_a_wrong_version_still_fails(tmp_path):
    _write(tmp_path, f"DISTRIBUTION-{VERSION}.json", "2.4.0")             # name is not trusted, content is checked
    with pytest.raises(RuntimeError, match="DISTRIBUTION_VERSION_MISMATCH"):
        provenance(tmp_path)


def test_override_must_exist_and_carry_the_version(tmp_path, monkeypatch):
    # C-29: the override applies to this installation (ROOT) only, so it is exercised on ROOT
    monkeypatch.setenv("SUPEROPT_DISTRIBUTION_MANIFEST", str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="DISTRIBUTION_MANIFEST_OVERRIDE_MISSING"):
        provenance(B.ROOT)
    _write(tmp_path, "owner.json", "2.4.0")
    monkeypatch.setenv("SUPEROPT_DISTRIBUTION_MANIFEST", str(tmp_path / "owner.json"))
    with pytest.raises(RuntimeError, match="DISTRIBUTION_VERSION_MISMATCH"):
        provenance(B.ROOT)
    _write(tmp_path, "owner.json", VERSION)
    assert distribution_manifest_path(B.ROOT) == tmp_path / "owner.json" == manifest_path_for(B.ROOT)


def test_inventory_and_digest_checks_unchanged(tmp_path):
    _write(tmp_path, f"DISTRIBUTION-{VERSION}.json", VERSION, {"z3": {"sha256": "0" * 64}})
    with pytest.raises(RuntimeError, match="TOOLCHAIN_DRIFT:INVALID_INVENTORY"):
        verify_system_tools(tmp_path)
    tools = {t: {"status": "ABSENT"} for t in SYSTEM_TOOLS}
    _write(tmp_path, f"DISTRIBUTION-{VERSION}.json", VERSION, tools)
    with pytest.raises(RuntimeError, match="TOOLCHAIN_DRIFT:MISSING_OR_INVALID"):
        verify_system_tools(tmp_path)


def test_digest_mismatch_is_drift(tmp_path, monkeypatch):
    import shutil
    z3 = shutil.which("z3")
    if not z3:
        pytest.fail("z3 required")
    real = str(Path(z3).resolve())
    tools = {t: {"path": real, "sha256": "0" * 64} for t in SYSTEM_TOOLS}
    monkeypatch.setattr(B.shutil if hasattr(B, "shutil") else __import__("shutil"), "which", lambda n, *a, **k: z3)
    _write(tmp_path, f"DISTRIBUTION-{VERSION}.json", VERSION, tools)
    with pytest.raises(RuntimeError, match="TOOLCHAIN_DRIFT:IDENTITY"):
        verify_system_tools(tmp_path)


def test_repository_manifests():
    assert json.loads((ROOT / "DISTRIBUTION.json").read_text())["version"] == "2.4.0"
    m = json.loads((ROOT / f"DISTRIBUTION-{VERSION}.json").read_text())
    assert m["release_status"] == "PREPARED_NOT_RELEASED" and set(m["system_tools"]) == SYSTEM_TOOLS
    assert provenance(ROOT)["version"] == VERSION


def test_override_applies_to_this_installation_only(tmp_path, monkeypatch):
    """C-29: SUPEROPT_DISTRIBUTION_MANIFEST names the manifest of THIS installation (ROOT); another tree keeps its own."""
    o = tmp_path / "owner.json"
    o.write_text((ROOT / "DISTRIBUTION-2.5.0.json").read_text())
    other = tmp_path / "other"
    other.mkdir()
    (other / "DISTRIBUTION.json").write_text("{}")
    monkeypatch.setenv("SUPEROPT_DISTRIBUTION_MANIFEST", str(o))
    assert distribution_manifest_path(ROOT) == o
    assert distribution_manifest_path(B.ROOT) == o
    assert distribution_manifest_path(other) == other / "DISTRIBUTION.json"
