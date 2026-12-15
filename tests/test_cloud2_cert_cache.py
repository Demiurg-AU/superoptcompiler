"""C-15: certificates bound to source, IR, machine code, flags, toolchain, hardware, contract, domain,
math-library conditions and characterization bytes; cache integrity; concurrent builds."""
import dataclasses
import json
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import runtime.certificate as C
import runtime.universal_kernel as uk
from runtime import numeric_characterization as ch
from runtime.hw import discovery as disc
from runtime.hw.contracts import Contract
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec

P32 = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")


def _k(tmp_path, op="fma", shape=(64,)):
    return select_and_build_universal_kernel(ComputeKernelSpec(name=f"c15_{op}", op=op, dtype="float32", shape=shape, contract=P32), tmp_path).compiled


def test_certificate_binds_every_item_and_verifies(tmp_path):
    k = _k(tmp_path)
    c = k.certificate
    for key in ("source_sha256", "ir_sha256", "machine_code_sha256", "flags", "toolchain", "hardware", "contract",
                "domain", "math_library", "characterization_files", "cert_sha256"):
        assert key in c, key
    assert C.verify(k) == {"status": "VALID", "mismatch": []}
    assert (Path(k.so_path).parent / "cert.json").exists()


def test_source_change_makes_it_stale(tmp_path, monkeypatch):
    k = _k(tmp_path)
    real = uk.emit_portable_c_kernel
    monkeypatch.setattr(uk, "emit_portable_c_kernel", lambda spec, symbol="k": real(spec, symbol) + "/* changed */\n")
    assert "source_sha256" in C.verify(k)["mismatch"]


def test_flags_change_makes_it_stale(tmp_path, monkeypatch):
    k = _k(tmp_path)
    real = uk._target_flags_for_profile
    monkeypatch.setattr(uk, "_target_flags_for_profile", lambda p: real(p) + ["-fno-unroll-loops"])
    assert "flags" in C.verify(k)["mismatch"]


def test_ir_is_recomputed(tmp_path):
    k = _k(tmp_path)
    k.certificate = dict(k.certificate, ir_sha256="0" * 64)
    m = C.verify(k)["mismatch"]
    assert "ir_sha256" in m and "cert_sha256" in m


def test_binary_replaced_is_refused(tmp_path):
    k = _k(tmp_path)
    p = Path(k.so_path)
    tmp = p.with_suffix(".x")
    tmp.write_bytes(p.read_bytes() + b"\0")
    tmp.replace(p)
    assert "machine_code_sha256" in C.verify(k)["mismatch"]
    with pytest.raises(RuntimeError, match="CERTIFICATE_STALE"):
        k.run_certified({"a": np.ones(64, np.float32), "b": np.ones(64, np.float32), "c": np.ones(64, np.float32)})


def test_toolchain_change_makes_it_stale(tmp_path):
    k = _k(tmp_path)
    k.certificate = dict(k.certificate, toolchain=dict(k.certificate["toolchain"], clang_sha256="1" * 64))
    assert "toolchain.clang_sha256" in C.verify(k)["mismatch"]


def test_hardware_without_the_profile_is_incompatible(tmp_path):
    k = _k(tmp_path)
    hw = disc.discover()
    weak = replace(hw, cpu_features=frozenset(), os_enabled=frozenset({"sse2"}) if hw.arch == "x86_64" else frozenset(), source="EMULATED")
    v = C.verify(k, weak)
    assert v["status"] == "INCOMPATIBLE_ENVIRONMENT" or k.profile == "scalar_c"


def test_contract_change_makes_it_stale(tmp_path):
    k = _k(tmp_path)
    k.certified_contract = Contract("PROVEN_BOUNDED", eps_ulp=1e-3, reference="scalar_reference", error_kind="abs")
    assert "contract" in C.verify(k)["mismatch"]


def test_domain_change_makes_it_stale(tmp_path, monkeypatch):
    k = _k(tmp_path)
    monkeypatch.setitem(uk.CERT_DOMAIN, "elementwise", {"a": 4.0, "b": 2.0, "c": 2.0})
    assert "domain" in C.verify(k)["mismatch"]


def test_math_library_and_characterization_bytes_are_bound(tmp_path, monkeypatch):
    if ch.load("expf_rel_rig") is None:              # no characterization of this machine: PROVEN is refused
        from runtime.hw.dispatch import BackendRefused
        with pytest.raises(BackendRefused):
            _k(tmp_path, "softmax", (18,))
        return
    k = _k(tmp_path, "softmax", (18,))
    if not k.certificate["characterization_files"]:
        assert k.derivation is None or k.certificate["math_library"]
        return
    cur = dict(ch.machine_conditions())
    monkeypatch.setattr(ch, "machine_conditions", lambda: dict(cur, libm_sha256="0" * 64))
    assert "math_library" in C.verify(k)["mismatch"]
    monkeypatch.setattr(ch, "machine_conditions", lambda: cur)
    monkeypatch.setattr(C, "characterization_files", lambda op: {"expf_rel-x.json": "2" * 64})
    assert "characterization_files" in C.verify(k)["mismatch"]


def test_persisted_certificate_corrupt_or_edited_is_refused(tmp_path):
    k = _k(tmp_path)
    d = Path(k.so_path).parent
    assert C.load_certified_kernel(d).so_sha256 == k.so_sha256
    rec = json.loads((d / "cert.json").read_text())
    rec["certificate"]["contract"]["eps_ulp"] = 1.0                  # widen the certified bound in the file
    (d / "cert.json").write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="CERTIFICATE_STALE:.*cert_sha256"):
        C.load_certified_kernel(d)
    (d / "cert.json").write_text("{trunc")
    with pytest.raises(RuntimeError, match="CERTIFICATE_CORRUPT"):
        C.load_certified_kernel(d)


def test_concurrent_builds_into_one_directory(tmp_path):
    spec = ComputeKernelSpec(name="c15_cc", op="fma", dtype="float32", shape=(64,), contract=P32)
    out, errs = [], []

    def go():
        try:
            out.append(select_and_build_universal_kernel(spec, tmp_path).compiled)
        except Exception as e:      # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len({k.so_sha256 for k in out}) == 1
    assert all(C.verify(k)["status"] == "VALID" for k in out)
    assert not [p for p in tmp_path.rglob(".*") if p.is_file()]          # no temporary file left behind


def test_corrupted_probe_cache_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    exe, obj = disc.build_probe()
    good = exe.read_bytes()
    exe.write_bytes(b"#!/bin/sh\necho '{}'\n")
    disc.PROBE_CACHE_EVENTS.clear()
    exe2, _ = disc.build_probe()
    assert exe2.read_bytes() == good and disc.PROBE_CACHE_EVENTS[0]["event"] == "PROBE_CACHE_CORRUPT_REBUILT"
    (exe.parent / (exe.name + ".sha256")).unlink()
    disc.PROBE_CACHE_EVENTS.clear()
    disc.build_probe()
    assert disc.PROBE_CACHE_EVENTS[0]["event"] == "PROBE_CACHE_UNVERIFIABLE_REBUILT"


def test_research_mode_has_no_certificate(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPEROPT_TOOLCHAIN_MODE", "RESEARCH")
    k = uk.compile_and_certify_kernel(ComputeKernelSpec(name="c15_r", op="fma", dtype="float32", shape=(64,),
                                      contract=Contract("UNVERIFIED")), tmp_path, profile="scalar_c")
    assert k.research and k.certificate is None
    with pytest.raises(RuntimeError, match="CERTIFICATE_STALE:NO_CERTIFICATE"):
        k.run_certified({"a": np.ones(64, np.float32), "b": np.ones(64, np.float32), "c": np.ones(64, np.float32)})


# ---- ENV-RECHAR-01: the real glibc 2.39-0ubuntu8.12 -> 8.13 update as a negative control ----
OLD_KEY = "27bb648d33e12c71"


def _old_env():
    """Conditions and characterization files recorded under the previous libm (kept unchanged in the repo)."""
    files = sorted(ch.DATA.glob(f"*-{OLD_KEY}.json"))
    cond = json.loads(files[0].read_text())["conditions"]
    return {k: cond.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")}, files


def _resign(c: dict) -> dict:
    body = {k: v for k, v in c.items() if k != "cert_sha256"}
    return body | {"cert_sha256": C.sha256_bytes(json.dumps(body, sort_keys=True, default=str).encode())}


@pytest.fixture
def host_chars():
    """REAL when this host has characterizations backed by C-23 reproduction receipts, otherwise NONE.
    CHAR-PROVENANCE-01: no synthetic or relabelled characterization is ever created here; on a host without its
    own reproduced measurements the tests check the refusal instead."""
    return "REAL" if ch.load("expf_rel_rig") is not None else "NONE"


def _refused_without_chars(tmp_path, host_chars) -> bool:
    if host_chars == "REAL":
        return False
    from runtime.hw.dispatch import BackendRefused
    with pytest.raises(BackendRefused):
        _k(tmp_path / "refused", "softmax", (18,))
    return True


def _proven_softmax(tmp_path):
    k = _k(tmp_path, "softmax", (18,))
    assert k.derivation and k.certificate["characterization_files"] and k.certificate["math_library"]
    return k


def test_old_environment_certificate_is_refused_in_the_new_environment(tmp_path, host_chars):
    if _refused_without_chars(tmp_path, host_chars):
        return
    old_math, old_files = _old_env()
    assert old_math != C.math_conditions("softmax")                   # the environments really differ
    k = _proven_softmax(tmp_path)
    d = Path(k.so_path).parent
    rec = json.loads((d / "cert.json").read_text())
    kinds = C._CHAR_KINDS["softmax"]
    rec["certificate"] = _resign(dict(rec["certificate"], math_library=old_math, characterization_files={
        f.name: C.sha256_bytes(f.read_bytes()) for f in old_files if any(f.name.startswith(x + "-") for x in kinds)}))
    (d / "cert.json").write_text(json.dumps(rec))                     # a well-formed, correctly signed old certificate
    with pytest.raises(RuntimeError, match="CERTIFICATE_STALE:.*math_library.*characterization_files"):
        C.load_certified_kernel(d)


def test_new_certificate_in_its_environment_is_accepted_only_after_verification(tmp_path, host_chars, monkeypatch):
    if _refused_without_chars(tmp_path, host_chars):
        return
    k = _proven_softmax(tmp_path)
    d = Path(k.so_path).parent
    calls = []
    real = C.verify
    monkeypatch.setattr(C, "verify", lambda kern, hw=None: calls.append(1) or real(kern, hw))
    k2 = C.load_certified_kernel(d)
    assert calls and k2.certificate["math_library"] == C.math_conditions("softmax")
    x = np.linspace(-2, 2, 18).astype(np.float32)
    out = k2.run_certified({"a": x})
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("damage", ["truncated", "negative_max", "nan_max", "no_conditions"])
def test_damaged_characterization_is_refused(tmp_path, host_chars, monkeypatch, damage):
    import shutil
    src = ch.DATA / "expf_rel_rig-215130c480d9ad22.json"           # a real committed measurement
    data = tmp_path / "data"
    shutil.copytree(ch.DATA, data)
    f = data / f"expf_rel_rig-{ch.conditions_key()}.json"
    if not f.exists():
        shutil.copy(src, f)
    rec = json.loads(f.read_text())
    if damage == "truncated":
        f.write_text(f.read_text()[: len(f.read_text()) // 2])
    elif damage == "no_conditions":
        rec.pop("conditions")
        f.write_text(json.dumps(rec))
    else:
        rec["max_rel_error"] = -1.0 if damage == "negative_max" else float("nan")
        f.write_text(json.dumps(rec))
    assert ch._read_valid(f) is None                                   # host-independent: the parser refuses
    monkeypatch.setattr(ch, "DATA", data)
    assert ch.load("expf_rel_rig") is None
    from runtime.hw.dispatch import BackendRefused
    with pytest.raises(BackendRefused):
        _k(tmp_path / "k", "softmax", (18,))                           # PROVEN is refused, nothing half-used


def test_missing_characterization_refuses_certification(tmp_path, monkeypatch):
    monkeypatch.setattr(ch, "DATA", tmp_path / "empty")
    from runtime.hw.dispatch import BackendRefused
    with pytest.raises(BackendRefused):
        _k(tmp_path / "k", "softmax", (18,))


def test_incompatible_certificate_is_never_applied_automatically(tmp_path, host_chars):
    if _refused_without_chars(tmp_path, host_chars):
        return
    old_math, _ = _old_env()
    k = _proven_softmax(tmp_path)
    d = Path(k.so_path).parent
    rec = json.loads((d / "cert.json").read_text())
    rec["certificate"] = _resign(dict(rec["certificate"], math_library=old_math))
    (d / "cert.json").write_text(json.dumps(rec))
    again = _k(tmp_path, "softmax", (18,))                            # same out_dir: rebuild, not reuse
    assert again.certificate["math_library"] == C.math_conditions("softmax")
    assert C.verify(again)["status"] == "VALID"
    users = [p for p in (Path(__file__).resolve().parents[1] / "runtime").rglob("*.py")
             if '"cert.json"' in p.read_text() and p.name != "certificate.py"]
    assert users == []                                               # only certificate.py reads/writes cert.json
