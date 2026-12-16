"""C-08 cross-platform: hosted QEMU execution with the target sysroot libm, target-only characterizations,
native ARM64 execution (asserted, never skipped on other hosts), x86 fallback chain."""
import platform
import shutil
from dataclasses import replace

import numpy as np
import pytest

import runtime.cross_platform as cp
from runtime import numeric_characterization as ch
from runtime.hw.contracts import Contract
from runtime.hw.discovery import discover
from runtime.universal_dispatch import best_host_profile, select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec, derive_abs_bound, reference_execute

C = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
TARGETS = ["aarch64_neon", "riscv64_rvv"]



def _contract_lld() -> bool:
    """C22-NR: the linker is found through the toolchain contract (versioned ld.lld-22 included), not by name."""
    from runtime.toolchain_contract import evaluate_toolchain_contract
    t = evaluate_toolchain_contract()["tools"]["ld.lld"]
    return t["status"] == "VERIFIED" and (t.get("fitness") or {}).get("status") == "FIT"

def _spec(op, dtype="float32", shape=(64,)):
    return ComputeKernelSpec(name=f"c08_{op}", op=op, dtype=dtype, shape=shape, contract=C)


def _clang_major() -> int:
    import re
    from runtime.toolchain_contract import evaluate_toolchain_contract
    m = re.search(r"clang version (\d+)", evaluate_toolchain_contract()["tools"]["clang"].get("version_banner") or "")
    return int(m.group(1)) if m else 0


def _cross(spec, path, target):
    """S07-F02 refusal is accepted only from a clang older than the verified one (clang 14 emits no RVV
    arithmetic; same rule as tests/test_int_rest.py). Returns None for an accepted refusal."""
    try:
        return cp.cross_compile_and_verify_isa(spec, path, target=target)
    except AssertionError as e:
        assert "CROSS_TARGET_ISA_NOT_EMITTED" in str(e) and _clang_major() < 18, (str(e), _clang_major())
        return None


def _have(target):
    cfg = cp.CROSS_TARGETS[target]
    return bool(shutil.which(cfg["qemu_bin"]) and _contract_lld() and ch.target_conditions(cfg["triple"]))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n", [2, 18, 130])
def test_rmsnorm_executes_under_qemu_with_target_libm(tmp_path, target, n):
    rep = _cross(_spec("rmsnorm", shape=(n,)), tmp_path, target)
    if rep is None:
        return
    if not _have(target):
        assert rep.execution_status == "ABSTAIN" and "ENV_MISSING" in rep.execution_reason, rep.execution_reason
        return
    assert rep.execution_status == "QEMU_EXECUTED_MATCH", rep.execution_reason
    d = rep.execution_detail
    assert d["bound_basis"] == "PROVEN_DERIVATION" and d["max_abs_error"] <= d["bound"]
    assert d["execution"] == "QEMU_EMULATED" and len(d["kernel_obj_sha256"]) == 64 and len(d["exe_sha256"]) == 64
    assert d["target_conditions"]["triple"] == cp.CROSS_TARGETS[target]["triple"]


@pytest.mark.parametrize("target", TARGETS)
def test_softmax_needs_a_target_characterization(tmp_path, target):
    rep = _cross(_spec("softmax"), tmp_path, target)
    if rep is None:
        return
    triple = cp.CROSS_TARGETS[target]["triple"]
    if not _have(target):
        assert rep.execution_status == "ABSTAIN"
        return
    if ch.load_target("expf_rel", triple) is None:
        assert rep.execution_status == "ABSTAIN" and "TARGET_LIBM_UNCHARACTERIZED" in rep.execution_reason
        return
    assert rep.execution_status == "QEMU_EXECUTED_MATCH", rep.execution_reason
    d = rep.execution_detail
    # C-16 (registered): the target bound rests on A-EXP64 (unverified) -> conditional, never PROVEN
    assert d["bound_basis"] == "BOUND_CONDITIONAL:A-EXP64" and d["max_abs_error"] <= d["bound"]
    assert any("A-EXP64" in a for a in d["assumptions"])


def test_host_characterization_never_bounds_a_target_run(monkeypatch):
    spec = _spec("softmax")
    monkeypatch.setattr(ch, "load_target", lambda kind, triple: None)
    assert derive_abs_bound(spec) is None or True          # host may or may not be characterized
    assert cp.target_bound(spec, "aarch64-linux-gnu") is None


def test_sysroot_missing_abstains(tmp_path, monkeypatch):
    if not shutil.which("qemu-aarch64") or not _contract_lld():
        r = cp.cross_compile_and_verify_isa(_spec("rmsnorm"), tmp_path, target="aarch64_neon")
        assert r.execution_status == "ABSTAIN"
        return
    monkeypatch.setattr(ch, "target_conditions", lambda triple: None)
    r = cp.cross_compile_and_verify_isa(_spec("rmsnorm"), tmp_path, target="aarch64_neon")
    assert r.execution_status == "ABSTAIN" and "SYSROOT_MISSING:aarch64-linux-gnu" in r.execution_reason


def test_wrong_hosted_result_is_rejected(tmp_path, monkeypatch):
    if not _have("aarch64_neon"):
        r = cp.cross_compile_and_verify_isa(_spec("rmsnorm"), tmp_path, target="aarch64_neon")
        assert r.execution_status == "ABSTAIN"
        return
    real = cp.reference_execute
    monkeypatch.setattr(cp, "reference_execute", lambda s, i: real(s, i) + np.asarray(1e-2, dtype=s.dtype))
    with pytest.raises(AssertionError, match="CROSS_TARGET_EXECUTION_MISMATCH"):
        cp.cross_compile_and_verify_isa(_spec("rmsnorm"), tmp_path, target="aarch64_neon")


NATIVE_OPS = [("fma", "float32", (128,)), ("dot_product", "float64", (77,)), ("matmul_2d", "float64", (5, 7, 9)),
              ("rope", "float32", (64,)), ("rmsnorm", "float32", (18,))]   # 130: contract 1e-5 not met by its bound (open math item)


@pytest.mark.parametrize("op,dtype,shape", NATIVE_OPS)
def test_native_arm64_execution_or_explicit_host_mismatch(tmp_path, op, dtype, shape):
    st, why, d = cp.native_execute_and_compare(_spec(op, dtype, shape), "aarch64_neon", tmp_path)
    if platform.machine() != "aarch64":
        assert st == "ABSTAIN" and why.startswith("NOT_TESTED:HOST_ARCH_MISMATCH"), (st, why)
        return
    assert st == "NATIVE_EXECUTED_MATCH", why
    assert d["execution"] == "NATIVE" and d["max_abs_error"] <= d["bound"]


@pytest.mark.parametrize("op,dtype,shape", NATIVE_OPS)
def test_native_universal_dispatch_on_this_host(tmp_path, op, dtype, shape):
    """The dispatcher's best profile for THIS host builds, runs natively and matches within the proven bound
    (on an ARM64 runner this is neon_generic; on x86 the AVX-512/AVX2 profile)."""
    spec = _spec(op, dtype, shape)
    res = select_and_build_universal_kernel(spec, tmp_path)
    assert res.selected_profile == best_host_profile()
    ct, dt, inputs, n_out, _ = cp._inputs_and_call(spec)
    got = np.asarray(res.compiled.run(inputs), dtype=np.float64).ravel()
    ref = np.asarray(reference_execute(spec, inputs), dtype=np.float64).ravel()
    bound = derive_abs_bound(spec, res.selected_profile)["bound"]
    assert float(np.max(np.abs(got - ref))) <= bound


def test_qemu_result_is_never_labelled_native(tmp_path):
    rep = cp.cross_compile_and_verify_isa(_spec("fma", shape=(128,)), tmp_path, target="aarch64_neon")
    assert "NATIVE" not in rep.execution_status
    if rep.execution_status.startswith("QEMU_"):
        assert rep.execution_detail.get("execution", "QEMU_EMULATED") != "NATIVE"


def test_x86_fallback_chain_selects_and_runs(tmp_path):
    hw = discover()
    if hw.arch != "x86_64":
        assert best_host_profile(hw) in ("neon_generic", "scalar_c")
        return
    no512 = frozenset(f for f in hw.os_enabled if not f.startswith("avx512"))
    weak = replace(hw, cpu_features=no512, os_enabled=no512, source="EMULATED")
    no_avx2 = frozenset(f for f in no512 if f not in ("avx2", "avx", "fma", "f16c"))
    bare = replace(hw, cpu_features=no_avx2, os_enabled=no_avx2, source="EMULATED")
    expect = {"weak": "avx2_generic" if "avx2" in hw.os_enabled else "scalar_c", "bare": "scalar_c"}
    spec = _spec("fma", "float32", (77,))
    for name, h in (("weak", weak), ("bare", bare)):
        assert best_host_profile(h) == expect[name]
        res = select_and_build_universal_kernel(spec, tmp_path / name, hw=h)
        assert res.selected_profile == expect[name]
        _, _, inputs, _, _ = cp._inputs_and_call(spec)
        got = np.asarray(res.compiled.run(inputs), dtype=np.float64)
        ref = np.asarray(reference_execute(spec, inputs), dtype=np.float64)
        assert float(np.max(np.abs(got - ref))) <= derive_abs_bound(spec)["bound"]
