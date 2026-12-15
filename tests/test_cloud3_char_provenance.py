"""C-23 CHAR-PROVENANCE-01: a characterization is usable only with a reproduction receipt of THIS host.

Synthetic data in these tests is always marked synthetic=True or lives in a temporary directory with a temporary
receipt store; the repository's data/ and the host receipt store are never written."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from runtime import numeric_characterization as ch
from runtime.numeric_characterization import provenance as pv

OLD, NEW = "27bb648d33e12c71", "215130c480d9ad22"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Empty data/ and receipt store in tmp (host key in tmp too): nothing real is touched."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(ch, "DATA", data)
    monkeypatch.setenv("SUPEROPT_RECEIPT_DIR", str(tmp_path / "receipts"))
    return data


def _relabel(src: Path, dst: Path, conditions: dict):
    rec = json.loads(src.read_text())
    rec["conditions"] = dict(rec["conditions"], **conditions)
    dst.write_text(json.dumps(rec))
    return rec


def _host():
    c = ch.machine_conditions()
    return {k: c.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy", "libm_path")}


def _forge_receipt(path: Path, rec: dict, **override):
    """A receipt written WITHOUT reproduction (what an attacker or a sloppy script would do)."""
    body = {"file": path.name, "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "environment": pv._env_of(path.name, rec),
            "program_digest": pv.program_digest(pv.program_group(path.name, rec["kind"])),
            "method": "forged", "reproduced": {}, "domain": rec.get("domain"), "inputs": rec.get("inputs")} | override
    (pv.store() / (path.name + ".receipt.json")).write_text(json.dumps(body | {"hmac": pv._mac(body)}))


def test_relabelled_real_characterization_from_another_environment_is_refused(sandbox):
    """The auditor's case: a REAL measurement (old libm) copied, its metadata replaced by this host's."""
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    _relabel(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f, _host())
    assert pv.check(f, json.loads(f.read_text())) == (False, "NO_RECEIPT")
    assert ch.load("expf_rel_rig") is None


def test_relabelled_target_characterization_is_refused(sandbox):
    """CE-2: the x86-64 measurement relabelled as the aarch64 target (rho below the true target rho)."""
    tri = "aarch64-linux-gnu"
    tc = ch.target_conditions(tri)
    if tc is None:
        pytest.fail("cross toolchain required (installed in CI)")
    f = sandbox / f"expf_rel-target-{tri}-{ch.target_key(tc)}.json"
    rec = json.loads((pv.HERE / "data" / f"expf_rel-{NEW}.json").read_text())
    f.write_text(json.dumps(dict(rec, conditions=tc)))
    assert ch.load_target("expf_rel", tri) is None


def test_receipt_from_another_host_key_is_refused(sandbox, tmp_path, monkeypatch):
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    rec = _relabel(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f, _host())
    _forge_receipt(f, rec)                                 # signed with the sandbox key
    assert pv.check(f, rec)[0]                             # control: same key -> accepted
    (pv.store() / "host.key").write_bytes(b"\x01" * 32)    # another host's key
    assert pv.check(f, rec) == (False, "RECEIPT_NOT_FROM_THIS_HOST_KEY")


def test_file_edited_after_receipt_is_refused(sandbox):
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    rec = _relabel(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f, _host())
    _forge_receipt(f, rec)
    rec["max_rel_error"] = rec["max_rel_error"] / 2
    f.write_text(json.dumps(rec))
    assert pv.check(f, rec) == (False, "FILE_CHANGED_AFTER_RECEIPT")
    assert ch.load("expf_rel_rig") is None


def test_program_changed_after_receipt_is_refused(sandbox, monkeypatch):
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    rec = _relabel(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f, _host())
    _forge_receipt(f, rec)
    monkeypatch.setattr(pv, "program_digest", lambda g: "0" * 64)
    assert pv.check(f, rec) == (False, "PROGRAM_CHANGED_AFTER_RECEIPT")


def test_receipt_for_another_environment_is_refused(sandbox):
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    rec = _relabel(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f, _host())
    _forge_receipt(f, rec, environment={"host": {"libm_sha256": "5dcc4d25" + "0" * 56}})
    assert pv.check(f, rec) == (False, "ENVIRONMENT_DIFFERS_FROM_RECEIPT")


def test_synthetic_data_is_never_loadable_even_with_a_receipt(sandbox):
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    rec = _relabel(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f, _host())
    rec["synthetic"] = True
    f.write_text(json.dumps(rec))
    _forge_receipt(f, rec)
    assert pv.check(f, rec) == (False, "SYNTHETIC")
    assert pv.reproduce(f)["status"] == "REFUSED:SYNTHETIC"
    assert ch.load("expf_rel_rig") is None


def test_reproduction_refuses_files_claiming_another_environment(sandbox):
    f = sandbox / f"expf_rel_rig-{ch.conditions_key()}.json"
    shutil.copy(pv.HERE / "data" / f"expf_rel_rig-{OLD}.json", f)   # NOT relabelled: says old libm
    if json.loads(f.read_text())["conditions"]["libm_sha256"] == ch.machine_conditions()["libm_sha256"]:
        pytest.fail("this host has the old libm; the control needs another environment")
    assert pv.reproduce(f)["status"] == "REFUSED:FILE_CONDITIONS_ARE_NOT_THIS_HOST"


def test_reproduction_compares_every_measured_field_by_real_re_execution(monkeypatch):
    """Real re-execution on a small stand-in domain (2^16 inputs): a claimed maximum that is not this host's
    is a MISMATCH; the true one is accepted."""
    monkeypatch.setattr(pv, "_bits", lambda x: 0x0000FFFF)          # domain {+0} U {-0 .. -tiny}: 65537 inputs
    true, _ = pv._reproduce_rig("expf_rel_rig", {"inputs": 65537, "max_rel_error": 0.0}, 1)
    good = {"inputs": 65537, "max_rel_error": true["max_rel_error"], "at": true["at"]}
    assert pv._reproduce_rig("expf_rel_rig", good, 1)[1] == []
    bad = dict(good, max_rel_error=true["max_rel_error"] / 2)
    assert any(d.startswith("max_rel_error") for d in pv._reproduce_rig("expf_rel_rig", bad, 1)[1])
    assert any(d.startswith("inputs") for d in pv._reproduce_rig("expf_rel_rig", dict(good, inputs=65536), 1)[1])


def test_committed_receipts_evidence_reproduced_every_used_file():
    ev = Path(__file__).resolve().parents[1] / "evidence/portability/CLOUD3/C-23/reproduction-host.jsonl"
    rows = [json.loads(l) for l in ev.read_text().splitlines() if l.strip()]
    used = {f"{k}-{NEW}.json" for k in ("expf_rel_rig", "expf_rel_wide_rig", "np_expf32_rel_wide_rig")} | \
           {f"{k}-{p}-{NEW}.json" for k in ("silu", "fused_swiglu") for p in ("scalar_c", "avx2_generic", "avx512_generic")}
    ok = {r["file"] for r in rows if r["status"] == "RECEIPT_WRITTEN"}
    assert used <= ok, used - ok
    assert all(r["status"] in ("RECEIPT_WRITTEN",) or r["status"].startswith("NOT_TESTED") for r in rows), rows
