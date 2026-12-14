"""Stage 07 tests: Cross-Platform Object ISA Verification & Composed Transformer Block (G01-G04, G07)."""
from __future__ import annotations

import numpy as np
import pytest

from runtime.cross_platform import (
    build_certified_transformer_block,
    cross_compile_and_verify_isa,
)
from runtime.hw.contracts import Contract
from runtime.universal_kernel import ComputeKernelSpec

@pytest.mark.parametrize("target", ["aarch64_neon", "riscv64_rvv"])
@pytest.mark.parametrize("op", ["fma", "rmsnorm", "dot_product"])
def test_stage07_cross_compile_emits_real_neon_and_rvv_instructions(tmp_path, target, op):
    req = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
    spec = ComputeKernelSpec(name=f"cross_{op}_{target}", op=op, dtype="float32", shape=(128,), contract=req)
    rep = cross_compile_and_verify_isa(spec, tmp_path / target, target=target, qemu_bin_override="__nonexistent_qemu__")
    assert rep.compile_status == "OBJECT_ISA_VERIFIED"
    assert len(rep.isa_markers_found) >= 1
    assert len(rep.obj_sha256) == 64
    assert rep.execution_status == "ABSTAIN"
    assert "ENV_MISSING" in rep.execution_reason

@pytest.mark.parametrize("dim", [16, 130])
def test_stage07_composed_transformer_block_end_to_end_certified(tmp_path, dim):
    block = build_certified_transformer_block(dim=dim, out_dir=tmp_path, dtype="float32")
    cert = block.to_certificate()
    from runtime.universal_dispatch import best_host_profile
    assert set(cert["selected_profiles"].values()) == {best_host_profile()}      # INT S07-F05
    assert len(cert["layer_sha256"]) == 4

    rng = np.random.default_rng(707 + dim)
    angles = rng.uniform(-3.14, 3.14, size=(dim // 2,))
    inputs = {
        "x": rng.uniform(-2.0, 2.0, size=(dim,)).astype(np.float32),
        "norm_weight": rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32),
        "cos": np.cos(angles).astype(np.float32),
        "sin": np.sin(angles).astype(np.float32),
        "up_proj": rng.uniform(-1.5, 1.5, size=(dim,)).astype(np.float32),
    }
    got = block.run(inputs)
    ref = block.reference_run(inputs)
    max_err = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
    assert max_err <= block.composite_contract.eps_ulp
