"""INT S07-F01 (real QEMU execution), S07-F02 (vector ISA by operands), S07-F05 (hardware-derived
expectations, safe refusal), F15/F17 (one failure-domain table)."""
from __future__ import annotations

from dataclasses import replace
import shutil

import numpy as np
import pytest

import runtime.cross_platform as cp
from runtime.hw.contracts import Contract
from runtime.hw.discovery import decode_arm64, discover
from runtime.hw.dispatch import BackendRefused
from runtime.toolchain_contract import classify_execution_error
from runtime.universal_dispatch import best_host_profile, host_can_execute
from runtime.universal_kernel import ComputeKernelSpec, compile_and_certify_kernel
from scripts.portability.owner_gate import classify_failure_domain

EXEC_OPS = [("fma", "float32", (128,)), ("dot_product", "float64", (77,)), ("matmul_2d", "float64", (5, 7, 9)),
            ("rope", "float32", (64,)), ("elementwise_add", "float64", (33,))]



def _contract_lld() -> bool:
    """C22-NR: the linker is found through the toolchain contract (versioned ld.lld-22 included), not by name."""
    from runtime.toolchain_contract import evaluate_toolchain_contract
    t = evaluate_toolchain_contract()["tools"]["ld.lld"]
    return t["status"] == "VERIFIED" and (t.get("fitness") or {}).get("status") == "FIT"

def _spec(op, dtype, shape):
    return ComputeKernelSpec(name=f"r_{op}", op=op, dtype=dtype, shape=shape, contract=Contract("UNVERIFIED"))


# ---- S07-F01 ----

def _clang_major() -> int:
    from runtime.toolchain_contract import evaluate_toolchain_contract
    import re
    banner = evaluate_toolchain_contract()["tools"]["clang"].get("version_banner") or ""
    m = re.search(r"clang version (\d+)", banner)
    return int(m.group(1)) if m else 0


@pytest.mark.parametrize("target", ["aarch64_neon", "riscv64_rvv"])
@pytest.mark.parametrize("op,dtype,shape", EXEC_OPS)
def test_cross_kernel_really_executes_under_qemu_or_abstains(tmp_path, target, op, dtype, shape):
    try:
        rep = cp.cross_compile_and_verify_isa(_spec(op, dtype, shape), tmp_path, target=target)
    except AssertionError as e:
        # S07-F02 is strict: an object without vector ARITHMETIC is refused. Observed: clang 14 (ubuntu-22.04 runners)
        # emits no RVV arithmetic for these kernels and no NEON arithmetic for the f64 dot product; clang 18 does.
        # The refusal is accepted only from a clang older than the one verified here; newer clangs must vectorize.
        assert "CROSS_TARGET_ISA_NOT_EMITTED" in str(e) and _clang_major() < 18, (str(e), _clang_major())
        return
    assert rep.execution_status != "QEMU_AVAILABLE"
    qemu = shutil.which(cp.CROSS_TARGETS[target]["qemu_bin"])
    if qemu and _contract_lld():
        assert rep.execution_status == "QEMU_EXECUTED_MATCH", rep.execution_reason
        d = rep.execution_detail
        assert d["max_abs_error"] <= d["bound"] and len(d["exe_sha256"]) == 64 and d["bound_basis"] == "PROVEN_DERIVATION"
    else:
        assert rep.execution_status == "ABSTAIN" and "ENV_MISSING" in rep.execution_reason


def test_libm_op_abstains_instead_of_claiming_execution(tmp_path, monkeypatch):
    # C-08 (registered): the precondition "no target libm" is now explicit; with a target sysroot and a TARGET
    # characterization softmax executes (tests/test_cloud_cross_platform.py).
    from runtime import numeric_characterization as ch
    monkeypatch.setattr(ch, "target_conditions", lambda triple: None)
    rep = cp.cross_compile_and_verify_isa(_spec("softmax", "float32", (64,)), tmp_path, target="aarch64_neon")
    assert rep.execution_status == "ABSTAIN"


def test_wrong_result_on_target_is_rejected(tmp_path, monkeypatch):
    if not (shutil.which("qemu-aarch64") and _contract_lld()):
        r = cp.cross_compile_and_verify_isa(_spec("fma", "float32", (64,)), tmp_path, target="aarch64_neon")
        assert r.execution_status == "ABSTAIN"
        return
    real = cp.reference_execute
    monkeypatch.setattr(cp, "reference_execute", lambda s, i: real(s, i) + np.asarray(1e-2, dtype=s.dtype))
    with pytest.raises(AssertionError, match="CROSS_TARGET_EXECUTION_MISMATCH"):
        cp.cross_compile_and_verify_isa(_spec("fma", "float32", (64,)), tmp_path, target="aarch64_neon")


# ---- S07-F02 ----

def test_scalar_instructions_are_not_vector_isa():
    scalar = "  10:\t1e212800 \tfadd\ts0, s0, s1\n  14:\t1e610800 \tfmul\td0, d0, d1\n  18:\t4e040400 \tdup\tv0.4s, v0.s[0]\n"
    assert cp.vector_arith_markers("aarch64_neon", scalar) == []
    vec = "  10:\t4e22d420 \tfadd\tv0.4s, v1.4s, v2.4s\n"
    assert cp.vector_arith_markers("aarch64_neon", vec) == ["fadd v0.4s, v1.4s, v2.4s"]
    assert cp.vector_arith_markers("riscv64_rvv", "  8:\t02000407 \tvle32.v\tv8, (a0)\n") == []
    assert cp.vector_arith_markers("riscv64_rvv", "  c:\t02a51457 \tvfadd.vv\tv8, v10, v12\n")


def test_unvectorized_object_is_rejected(tmp_path, monkeypatch):
    cfg = dict(cp.CROSS_TARGETS["aarch64_neon"], cflags=["-O1", "-fno-vectorize", "-fno-slp-vectorize", "-march=armv8-a+nosimd"])
    monkeypatch.setitem(cp.CROSS_TARGETS, "aarch64_neon", cfg)
    with pytest.raises(AssertionError, match="CROSS_TARGET_ISA_NOT_EMITTED"):     # scalar 'fadd s0, s0, s1' only
        cp.cross_compile_and_verify_isa(_spec("elementwise_add", "float32", (128,)), tmp_path, target="aarch64_neon",
                                        qemu_bin_override="__nonexistent_qemu__")


# ---- S07-F05 ----

def test_host_cannot_execute_profile_is_refused_not_run(tmp_path):
    hw = discover()
    no512 = frozenset(f for f in hw.os_enabled if not f.startswith("avx512"))
    weak = replace(hw, cpu_features=no512, os_enabled=no512, source="EMULATED")
    spec = ComputeKernelSpec(name="f5", op="fma", dtype="uint64", shape=(32,),
                             contract=Contract("BIT_EXACT@cross", cross_backends=frozenset({"scalar_reference", "avx512_generic"})))
    with pytest.raises(BackendRefused, match="HOST_CANNOT_EXECUTE_PROFILE:avx512_generic"):
        compile_and_certify_kernel(spec, tmp_path, profile="avx512_generic", hw=weak)


def test_best_profile_follows_hardware():
    hw = discover()
    best = best_host_profile(hw)
    assert host_can_execute(best, hw)[0]
    arm = replace(decode_arm64(hwcap=3, hwcap2=0, source="EMULATED"), cpu_features=frozenset({"fp", "asimd"}),
                  os_enabled=frozenset({"fp", "asimd"}))
    assert best_host_profile(arm) == "neon_generic"
    bare = replace(arm, cpu_features=frozenset(), os_enabled=frozenset())
    assert best_host_profile(bare) == "scalar_c"


# ---- F15/F17 ----

@pytest.mark.parametrize("text,domain", [
    ("RuntimeError: CPU_COMPATIBILITY_HOLD:UNSUPPORTED_CPU_MODEL:0", "CPU_CONTRACT"),
    ("superoptc: ENV_CHECK_FAILED:ALIVE_TV_MISSING: x", "ENV_MISSING"),
    ("FileNotFoundError: [Errno 2] No such file or directory: 'clang-22'", "ENV_MISSING"),
    ("RuntimeError: DISTRIBUTION_VERSION_MISMATCH", "TOOLCHAIN_DRIFT"),
    ("TOOLCHAIN_NOT_READY:TOOLCHAIN_DRIFT:TOOL_UNFIT", "TOOLCHAIN_DRIFT"),
    ("AssertionError: assert 'ABSTAIN' == 'PASS'", "VERIFIER_ABSTAIN"),
    ("RuntimeError: Baseline verification failed", "BASELINE_DRIFT"),
    ("BackendRefused: HOST_CANNOT_EXECUTE_PROFILE:avx512_generic", "CPU_CONTRACT"),
    ("AssertionError: assert 3 == 4", "COMPILER_DEFECT"),
])
def test_one_domain_table(text, domain):
    assert classify_failure_domain(text)["domain"] == domain
    ce = classify_execution_error(text)["domain"]
    assert ce == domain or (domain in ("CPU_CONTRACT", "BASELINE_DRIFT") and ce == "COMPILER_DEFECT")
