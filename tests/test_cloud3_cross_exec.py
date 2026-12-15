"""C-28: host-native execution (x86-64 here, ARM64 on the CI runner), refusal of foreign targets, concurrent
builds into one cache, FP state restored after calls, fallback."""
import ctypes
import json
import multiprocessing as mpc
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from runtime import cross_platform as cp
from runtime import fpenv
from runtime.hw.contracts import Contract
from runtime.universal_dispatch import select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
import cross_matrix as cm  # noqa: E402

FOREIGN = {"x86_64": "aarch64_neon", "aarch64": "riscv64_rvv"}.get(platform.machine(), "aarch64_neon")


@pytest.mark.parametrize("op", ["elementwise_add", "fma", "dot_product", "rmsnorm", "softmax"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_cells_on_this_host(tmp_path, op, dtype):
    for n in (1, 2, 3, 15, 16, 17, 33, 130):
        for p in cm.native_profiles():
            c = cm.native_cell(op, dtype, n, p, tmp_path / f"{p}-{n}")
            assert c["arch"] == platform.machine()
            # C-30: the x86 profile list is fixed; a runner without that ISA (CI runner models vary) must refuse
            # safely, never run or pass. The gate is judged independently of the cell.
            from runtime.hw.discovery import discover
            from runtime.universal_dispatch import host_can_execute
            if host_can_execute(p, discover())[0]:
                assert c["class"] == "NATIVE_EXECUTED" and c["status"] == "PASS", c
            else:
                assert c["class"] == "NOT_TESTED" and c["reason"].startswith("HOST_CANNOT_EXECUTE:") and "status" not in c, c


def test_native_profiles_cover_the_vector_unit():
    expect = {"x86_64": "avx2_generic", "aarch64": "neon_generic"}.get(platform.machine())
    assert expect is None or expect in cm.native_profiles()


def test_foreign_target_is_refused_never_emulated_as_native(tmp_path):
    st, why, _ = cp.native_execute_and_compare(cm.spec("fma", "float32", 17), FOREIGN, tmp_path)
    assert st == "ABSTAIN" and "HOST_ARCH_MISMATCH" in why


def _build(args):
    out, n = args
    sp = cm.spec("dot_product", "float64", n)
    r = select_and_build_universal_kernel(sp, Path(out))
    from runtime.certificate import verify
    return r.compiled.profile, r.compiled.so_sha256, str(r.compiled.so_path), verify(r.compiled)["status"]


def test_concurrent_builds_into_one_cache_directory(tmp_path):
    with mpc.get_context("spawn").Pool(4) as pool:
        res = pool.map(_build, [(str(tmp_path), 257)] * 8)
    assert len({r[1] for r in res}) == 1 and len({r[2] for r in res}) == 1      # one artifact, one digest
    assert all(r[3] == "VALID" for r in res)


def _certified(tmp_path):
    c = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
    return select_and_build_universal_kernel(ComputeKernelSpec(name="c28", op="fma", dtype="float32", shape=(64,),
                                                               contract=c), tmp_path).compiled


def test_fp_state_is_restored_after_a_certified_call(tmp_path):
    k = _certified(tmp_path)
    x = cp._inputs_and_call(k.spec)[2]
    before = fpenv.raw_state()
    for _ in range(5):
        k.run_certified(x)
    assert fpenv.raw_state() == before
    m = ctypes.CDLL("libm.so.6")
    m.fesetround(0x400 if platform.machine() == "x86_64" else 0x800000)     # FE_DOWNWARD
    try:
        changed = fpenv.raw_state()
        assert changed != before                                             # the probe really sees the mode
        with pytest.raises(RuntimeError, match="NUMERIC_MODE_VIOLATION"):
            k.run_certified(x)
        assert fpenv.raw_state() == changed                                  # a refusal does not touch it either
    finally:
        m.fesetround(0)
    assert fpenv.raw_state() == before


def test_fallback_records_the_refused_profile(tmp_path, monkeypatch):
    import runtime.universal_dispatch as ud
    real = ud.compile_and_certify_kernel
    first = cm.native_profiles()[-1] if platform.machine() != "x86_64" else None
    if first is None:
        # C-30: refuse the first profile THIS host would really use (CI runner models vary; without AVX-512 the
        # dispatcher never reaches avx512_generic, so injecting there would test nothing)
        from runtime.hw.discovery import discover
        from runtime.universal_dispatch import host_can_execute
        first = next(p for p in ud.UNIVERSAL_PREFERENCE if host_can_execute(p, discover())[0])

    def flaky(spec, out_dir, *a, **k):
        if k.get("profile") == (first or ud.UNIVERSAL_PREFERENCE[0]):
            raise ud.BackendRefused("INJECTED_REFUSAL")
        return real(spec, out_dir, *a, **k)
    monkeypatch.setattr(ud, "compile_and_certify_kernel", flaky)
    r = select_and_build_universal_kernel(cm.spec("fma", "float32", 33), tmp_path)
    js = json.dumps(r.to_dict(), default=str)
    assert "INJECTED_REFUSAL" in js and r.compiled.profile != (first or ud.UNIVERSAL_PREFERENCE[0])
    with pytest.raises(ud.BackendRefused):
        select_and_build_universal_kernel(cm.spec("fma", "float32", 33), tmp_path / "f",
                                          forced=first or ud.UNIVERSAL_PREFERENCE[0])


def test_arm64_runner_evidence_native_matrix():
    """Committed artifact of the arm64 CI job (C-28): every cell ran natively on aarch64 and passed."""
    ev = json.loads((ROOT / "evidence/portability/CLOUD3/C-28/arm64-native-matrix.json").read_text())
    assert ev["host"] == "aarch64" and len(ev["cells"]) == 5 * 2 * len(cm.SIZES) * 2
    for c in ev["cells"]:
        assert c["arch"] == "aarch64" and c["class"] == "NATIVE_EXECUTED" and c["status"] == "PASS", c
        assert c["elf"]["e_machine"] == 183 and c["max_abs_error"] <= c["bound"]
    assert {c["where"] for c in ev["cells"]} == {"scalar_c", "neon_generic"}
