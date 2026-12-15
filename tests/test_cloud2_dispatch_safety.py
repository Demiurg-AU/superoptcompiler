"""C-14: backend auto-selection safety - hardware, ABI, numeric contract, OS state, forced selection,
safe fallback, refusal without a certified kernel, independence from earlier runs."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import runtime.universal_dispatch as ud
import runtime.universal_kernel as uk
from runtime.hw.contracts import Contract
from runtime.hw.discovery import discover
from runtime.hw.dispatch import BackendRefused
from runtime.universal_dispatch import best_host_profile, select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec, elf_matches_host

E32 = Contract("EMPIRICALLY_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
E64 = Contract("EMPIRICALLY_BOUNDED", eps_ulp=1e-12, reference="scalar_reference", error_kind="abs")
HW = discover()


def _s(op="elementwise_add", dtype="float32", shape=(16,), c=None):
    return ComputeKernelSpec(name=f"c14_{op}_{dtype}", op=op, dtype=dtype, shape=shape, contract=c or (E32 if dtype == "float32" else E64))


def _x86_only():
    return HW.arch == "x86_64"


# ---- independence from earlier runs ----

def test_second_build_in_same_dir_runs_its_own_code(tmp_path):
    """Observed before C-14: the float64 build ran the float32 library mapped by the first build."""
    a = select_and_build_universal_kernel(_s(dtype="float32"), tmp_path)
    b = select_and_build_universal_kernel(_s(dtype="float64"), tmp_path)
    assert np.array_equal(b.compiled.run({"a": np.ones(16), "b": np.ones(16)}), np.full(16, 2.0))
    assert np.array_equal(a.compiled.run({"a": np.ones(16, np.float32), "b": np.ones(16, np.float32)}), np.full(16, 2.0, np.float32))
    assert Path(a.compiled.so_path).parent != Path(b.compiled.so_path).parent


def test_selection_does_not_depend_on_call_order():
    if not _x86_only():
        return
    no512 = frozenset(f for f in HW.os_enabled if not f.startswith("avx512"))
    weak = replace(HW, cpu_features=no512, os_enabled=no512, source="EMULATED")
    seq1 = [select_and_build_universal_kernel(_s(), hw=h, compile_binary=False).selected_profile for h in (HW, weak, HW)]
    seq2 = [select_and_build_universal_kernel(_s(), hw=h, compile_binary=False).selected_profile for h in (weak, HW, weak)]
    assert seq1 == [seq1[0], seq2[0], seq1[0]] and seq2 == [seq2[0], seq1[0], seq2[0]]
    assert (seq1[0] != seq2[0]) == ("avx512f" in HW.os_enabled)


def test_backend_env_leftover_is_validated(monkeypatch):
    monkeypatch.setenv("SUPEROPT_BACKEND", "no_such_backend")
    with pytest.raises(BackendRefused, match="UNKNOWN_BACKEND"):
        select_and_build_universal_kernel(_s(), compile_binary=False)


# ---- OS state / hardware / forced ----

def test_cpu_feature_disabled_by_os_is_never_selected():
    if not _x86_only():
        return
    from runtime.hw.registry import AVX512_SET
    os_off = frozenset(f for f in HW.os_enabled if not f.startswith("avx512"))
    h = replace(HW, cpu_features=HW.cpu_features | AVX512_SET, os_enabled=os_off, source="EMULATED")   # CPU yes, OS no
    r = select_and_build_universal_kernel(_s(), hw=h, compile_binary=False)
    d512 = next(d for d in r.decisions if d.kernel == "avx512_generic")
    assert r.selected_profile != "avx512_generic" and any(x.startswith("OS_STATE_DISABLED") for x in d512.reasons)
    with pytest.raises(BackendRefused, match="BACKEND_NOT_ELIGIBLE:avx512_generic"):
        select_and_build_universal_kernel(_s(), hw=h, forced="avx512_generic", compile_binary=False)


@pytest.mark.parametrize("forced", ["neon_generic", "avx512_generic"])
def test_forced_incompatible_backend_is_refused(forced, tmp_path):
    h = HW
    if forced == "avx512_generic":
        if not _x86_only():
            return
        h = replace(HW, cpu_features=frozenset(), os_enabled=frozenset({"sse2"}), source="EMULATED")
    elif HW.arch == "aarch64":
        return
    with pytest.raises(BackendRefused, match=f"BACKEND_NOT_ELIGIBLE:{forced}"):
        select_and_build_universal_kernel(_s(), tmp_path, hw=h, forced=forced)


def test_forced_backend_never_falls_back(tmp_path, monkeypatch):
    prof = best_host_profile()
    monkeypatch.setattr(ud, "compile_and_certify_kernel", lambda *a, **k: (_ for _ in ()).throw(AssertionError("INJECTED")))
    with pytest.raises(BackendRefused, match=f"BACKEND_NOT_CERTIFIABLE:{prof}"):
        select_and_build_universal_kernel(_s(), tmp_path, forced=prof)


def test_forced_contract_mismatch_refused(tmp_path):
    strict = Contract("PROVEN_BOUNDED", eps_ulp=1e-30, reference="scalar_reference", error_kind="abs")
    with pytest.raises(BackendRefused, match="CONTRACT_MISMATCH"):
        select_and_build_universal_kernel(_s("dot_product", "float32", (257,), strict), tmp_path, forced=best_host_profile())


# ---- fallback / refusal ----

def test_certification_failure_falls_back_and_is_recorded(tmp_path, monkeypatch):
    real = ud.compile_and_certify_kernel
    first = best_host_profile()

    def flaky(spec, out, *, profile, hw=None):
        if profile == first:
            raise AssertionError("INJECTED_CERT_FAILURE")
        return real(spec, out, profile=profile, hw=hw)
    monkeypatch.setattr(ud, "compile_and_certify_kernel", flaky)
    r = select_and_build_universal_kernel(_s(), tmp_path)
    if first == "scalar_c":                           # nothing after scalar_c: refusal is the only safe answer
        pytest.fail("unreachable: scalar_c is last")    # pragma: no cover
    assert r.selected_profile != first and r.compiled is not None
    d = next(x for x in r.decisions if x.kernel == first)
    assert not d.eligible and any("CERTIFICATION_FAILED:AssertionError:INJECTED_CERT_FAILURE" in x for x in d.reasons)


def test_no_certified_kernel_is_an_explicit_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(ud, "compile_and_certify_kernel", lambda *a, **k: (_ for _ in ()).throw(ValueError("CONTRACT_NOT_SATISFIED:x")))
    with pytest.raises(BackendRefused, match="NO_CERTIFIED_UNIVERSAL_KERNEL") as e:
        select_and_build_universal_kernel(_s(), tmp_path)
    assert "scalar_c:CERTIFICATION_FAILED" in str(e.value)


# ---- ABI ----

def test_host_abi_is_lp64_little_endian():
    ok, why = ud.host_abi()
    assert ok and why == "LP64_LE"


def test_host_abi_mismatch_makes_every_profile_ineligible(monkeypatch):
    monkeypatch.setattr(ud, "host_abi", lambda: (False, "POINTER_32"))
    with pytest.raises(BackendRefused, match="NO_ELIGIBLE_UNIVERSAL_KERNEL"):
        select_and_build_universal_kernel(_s(), compile_binary=False)


def test_foreign_elf_is_never_executed(tmp_path, monkeypatch):
    res = select_and_build_universal_kernel(_s(), tmp_path)
    assert elf_matches_host(res.compiled.so_path) == (True, "OK")
    h = bytearray(Path(res.compiled.so_path).read_bytes())
    for mach, name in ((183, "aarch64"), (243, "riscv64")):
        h[18:20] = mach.to_bytes(2, "little")
        p = tmp_path / f"foreign-{name}.so"
        p.write_bytes(bytes(h))
        ok, why = elf_matches_host(p)
        assert ok == (uk._HOST_E_MACHINE.get(__import__("platform").machine()) == mach)
    h[4] = 1
    p = tmp_path / "elf32.so"
    p.write_bytes(bytes(h))
    assert elf_matches_host(p) == (False, "ELFCLASS32")
    monkeypatch.setattr(uk, "elf_matches_host", lambda path: (False, "E_MACHINE:183!=62"))
    with pytest.raises(BackendRefused, match="ABI_MISMATCH"):
        uk.compile_and_certify_kernel(_s(), tmp_path / "x", profile="scalar_c")


def test_library_is_loaded_by_digest_not_by_path(tmp_path):
    """Same path, new bytes: a path-based dlopen returns the mapping made earlier (stale code)."""
    import dataclasses
    a = select_and_build_universal_kernel(_s(dtype="float32"), tmp_path / "a").compiled
    b = select_and_build_universal_kernel(_s(dtype="float64"), tmp_path / "b").compiled
    a.run({"a": np.ones(16, np.float32), "b": np.ones(16, np.float32)})        # maps a's bytes at a.so_path
    tmp = Path(a.so_path).with_suffix(".new")
    tmp.write_bytes(Path(b.so_path).read_bytes())
    tmp.replace(a.so_path)                                                      # b's bytes, a's path
    moved = dataclasses.replace(b, so_path=Path(a.so_path))
    out = moved.run({"a": np.ones(16), "b": np.full(16, 2.0)})
    assert np.array_equal(out, np.full(16, 3.0)), out
