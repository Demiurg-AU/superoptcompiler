"""Stage 06 tests: Automatic Hardware Backend Selection & Transformer Universal Kernels (G01-G04, G07)."""
from __future__ import annotations

from dataclasses import replace
import json
import subprocess
import sys

import pytest

from runtime.hw.contracts import Contract
from runtime.hw.discovery import decode_arm64, discover
from runtime.hw.dispatch import BackendRefused
from runtime.universal_dispatch import best_host_profile, select_and_build_universal_kernel
from runtime.universal_kernel import ComputeKernelSpec

@pytest.mark.parametrize("op", ["rmsnorm", "rope", "softmax", "fused_swiglu"])
@pytest.mark.parametrize("dim", [0, 2, 18, 130])
def test_stage06_transformer_layers_certified_on_avx512(tmp_path, op, dim):
    req = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
    spec = ComputeKernelSpec(name=f"{op}_{dim}", op=op, dtype="float32", shape=(dim,), contract=req)
    res = select_and_build_universal_kernel(spec, tmp_path, compile_binary=True)
    assert res.selected_profile == best_host_profile()          # INT S07-F05: by detected hardware
    assert res.compiled is not None
    assert res.compiled.certified_contract == req

def test_stage06_auto_dispatch_adapts_to_avx2_only_and_arm64_hardware(tmp_path):
    req = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
    spec = ComputeKernelSpec(name="rmsnorm_64", op="rmsnorm", dtype="float32", shape=(64,), contract=req)

    real_hw = discover()
    no_512 = frozenset(f for f in real_hw.os_enabled if not f.startswith("avx512"))
    hw_avx2 = replace(real_hw, cpu_features=no_512, os_enabled=no_512, source="EMULATED")
    sel_avx2 = select_and_build_universal_kernel(spec, tmp_path / "avx2", hw=hw_avx2, compile_binary=True)
    assert sel_avx2.selected_profile == "avx2_generic"
    assert sel_avx2.decisions[0].kernel == "avx512_generic" and not sel_avx2.decisions[0].eligible

    hw_arm = replace(decode_arm64(hwcap=3, hwcap2=0, source="EMULATED"), cpu_features=frozenset({"fp", "asimd"}), os_enabled=frozenset({"fp", "asimd"}))
    sel_arm = select_and_build_universal_kernel(spec, hw=hw_arm, compile_binary=False)
    assert sel_arm.selected_profile == "neon_generic"
    assert sel_arm.decisions[0].kernel == "avx512_generic" and not sel_arm.decisions[0].eligible

    with pytest.raises(BackendRefused):
        select_and_build_universal_kernel(spec, hw=hw_avx2, forced="avx512_generic", compile_binary=False)

def test_cli_select_backend_command():
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "select-backend", "--op", "softmax", "--dtype", "float32", "--dim", "128"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["selected_profile"] == best_host_profile()      # INT S07-F05
    assert data["hardware_arch"] == discover().arch
