"""Stage 05 tests: Universal Compute Kernel & CLI toolchain-status (G01, G02, G03, G04, G07)."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from runtime.hw.contracts import Contract
from runtime.universal_kernel import (
    ComputeKernelSpec,
    compile_and_certify_kernel,
    reference_execute,
)
from runtime.hw.dispatch import BackendRefused
from runtime.universal_dispatch import best_host_profile, host_can_execute

BEST = best_host_profile()          # INT S07-F05: expectations follow the detected hardware

def test_cli_toolchain_status_reports_verified_tools_and_capabilities():
    proc = subprocess.run(
        [rsys := sys.executable, "-m", "runtime.cli", "toolchain-status"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["contract_version"] == "04.1"
    assert payload["capabilities"]["smt_z3_verification"]["status"] == "READY"
    assert payload["capabilities"]["native_codegen_avx512"]["status"] == "READY"

@pytest.mark.parametrize("shape", [(0,), (1,), (7,), (17,), (257,)])
@pytest.mark.parametrize("profile", ["scalar_c", "avx2_generic", "avx512_generic"])
def test_stage05_universal_fma_uint64_bit_exact_across_profiles_and_tails(tmp_path, shape, profile):
    req = Contract("BIT_EXACT@cross", cross_backends=frozenset({"scalar_reference", profile}))
    spec = ComputeKernelSpec(name=f"fma_u64_{shape[0]}", op="fma", dtype="uint64", shape=shape, contract=req)
    if not host_can_execute(profile)[0]:            # INT S07-F05: safe refusal instead of SIGILL
        with pytest.raises(BackendRefused, match="HOST_CANNOT_EXECUTE_PROFILE"):
            compile_and_certify_kernel(spec, tmp_path / profile, profile=profile)
        return
    compiled = compile_and_certify_kernel(spec, tmp_path / profile, profile=profile)
    assert compiled.certified_contract == req
    if shape[0] >= 16 and profile == "avx512_generic":
        assert "zmm" in compiled.isa_markers
    if shape[0] >= 8 and profile == "avx2_generic":
        assert "ymm" in compiled.isa_markers

@pytest.mark.parametrize("shape", [(0, 0, 0), (3, 11, 5), (19, 23, 17)])
def test_stage05_universal_matmul_2d_edge_and_tail_shapes(tmp_path, shape):
    req = Contract("PROVEN_BOUNDED", eps_ulp=1e-12, reference="scalar_reference", error_kind="abs")
    spec = ComputeKernelSpec(name="matmul_f64", op="matmul_2d", dtype="float64", shape=shape, contract=req)
    compiled = compile_and_certify_kernel(spec, tmp_path, profile=BEST)
    assert compiled.certified_contract.mode == "PROVEN_BOUNDED"

def test_stage05_silu_float32_differential_against_scalar_reference(tmp_path):
    req = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
    spec = ComputeKernelSpec(name="silu_f32", op="silu", dtype="float32", shape=(131,), contract=req)
    compiled = compile_and_certify_kernel(spec, tmp_path, profile=BEST)
    rng = np.random.default_rng(505)
    x = rng.uniform(-6.0, 6.0, size=(131,)).astype(np.float32)
    np.testing.assert_allclose(compiled.run({"a": x}), reference_execute(spec, {"a": x}), rtol=1e-5, atol=1e-5)
