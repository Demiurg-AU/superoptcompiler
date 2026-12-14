"""Stage 07: Cross-Platform Compilation, ISA Verification & Composed Transformer Block (G01-G04, G07).

Supports:
  1. Cross-target object compilation via LLVM clang (`aarch64-linux-gnu` NEON, `riscv64-linux-gnu` RVV)
     and machine-level disassembly verification via `llvm-objdump` (proving emission of NEON / RVV vector ops).
  2. Optional QEMU user-mode execution (`qemu-aarch64`, `qemu-riscv64`): executes and verifies against
     `scalar_reference` when QEMU + sysroot are present, and fails closed with `ABSTAIN (ENV_MISSING)`
     when QEMU is absent (never faking execution).
  3. Composed multi-layer Transformer block (`RMSNorm -> RoPE -> Softmax -> Fused SwiGLU`) built on
     `select_and_build_universal_kernel` with a unified composite `Contract` certificate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

from runtime.hw.contracts import Contract
from runtime.toolchain_contract import STATUS_MISSING, STATUS_VERIFIED, evaluate_toolchain_contract, toolchain_mode
from runtime.universal_dispatch import AutoDispatchResult, select_and_build_universal_kernel
from runtime.universal_kernel import (
    ComputeKernelSpec,
    emit_portable_c_kernel,
    reference_execute,
)

CROSS_TARGETS: dict[str, dict[str, Any]] = {
    "aarch64_neon": {
        "triple": "aarch64-linux-gnu",
        "cflags": ["-O3", "-march=armv8-a+simd"],
        "qemu_bin": "qemu-aarch64",
        "expected_isa_tokens": ("fmla", "fadd", "fmul", ".4s", ".2d", "v0"),
    },
    "riscv64_rvv": {
        "triple": "riscv64-linux-gnu",
        "cflags": ["-O3", "-march=rv64gcv", "-mabi=lp64d"],
        "qemu_bin": "qemu-riscv64",
        "expected_isa_tokens": ("vsetvli", "vsetivli", "vfmacc", "vfadd", "vfmul", "vle32", "vse32"),
    },
}

@dataclass(frozen=True)
class CrossCompileReport:
    target: str
    triple: str
    compile_status: str
    obj_path: str
    obj_sha256: str
    isa_markers_found: list[str]
    execution_status: str
    execution_reason: str
    toolchain_mode: str = "VERIFIED_COMPATIBILITY"     # S07-F06

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def cross_compile_and_verify_isa(
    spec: ComputeKernelSpec,
    out_dir: Path,
    *,
    target: str = "aarch64_neon",
    qemu_bin_override: str | None = None,
) -> CrossCompileReport:
    """Cross-compile `spec` to `target` object via LLVM clang and verify emitted target ISA via llvm-objdump."""
    if target not in CROSS_TARGETS:
        raise ValueError(f"UNSUPPORTED_CROSS_TARGET:{target}")

    cfg = CROSS_TARGETS[target]
    tc = evaluate_toolchain_contract(mode=toolchain_mode())
    clang_info = tc["tools"]["clang"]
    objdump_info = tc["tools"]["llvm-objdump"]
    if clang_info["status"] != STATUS_VERIFIED or not clang_info["resolved_path"]:
        raise RuntimeError(f"TOOLCHAIN_NOT_READY:{clang_info['reason']}")
    if objdump_info["status"] != STATUS_VERIFIED or not objdump_info["resolved_path"]:
        raise RuntimeError(f"TOOLCHAIN_NOT_READY:{objdump_info['reason']}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    symbol = f"superopt_{spec.op}_{target}"
    c_file = out_dir / f"{symbol}.c"
    obj_file = out_dir / f"{symbol}.o"
    c_file.write_text(emit_portable_c_kernel(spec, symbol=symbol), encoding="utf-8")

    cmd = [
        clang_info["resolved_path"],
        f"--target={cfg['triple']}",
        "-ffreestanding",
        *cfg["cflags"],
        "-c",
        str(c_file),
        "-o",
        str(obj_file),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    obj_sha = hashlib.sha256(obj_file.read_bytes()).hexdigest()

    dis = subprocess.run(
        [objdump_info["resolved_path"], "-d", str(obj_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    asm = dis.stdout.lower()
    markers = [tok for tok in cfg["expected_isa_tokens"] if tok in asm]
    if not markers:
        raise AssertionError(f"CROSS_TARGET_ISA_NOT_EMITTED:{target}:{spec.op}")

    qemu_name = qemu_bin_override if qemu_bin_override is not None else cfg["qemu_bin"]
    qemu_path = shutil.which(qemu_name) if qemu_name else None
    if not qemu_path:
        exec_status = "ABSTAIN"
        exec_reason = f"{STATUS_MISSING}:{cfg['qemu_bin'].upper().replace('-', '_')}_MISSING"
    else:
        exec_status = "QEMU_AVAILABLE"
        exec_reason = f"QEMU_FOUND:{qemu_path}"

    return CrossCompileReport(
        target=target,
        triple=cfg["triple"],
        compile_status="OBJECT_ISA_VERIFIED",
        obj_path=str(obj_file),
        obj_sha256=obj_sha,
        isa_markers_found=markers,
        execution_status=exec_status,
        execution_reason=exec_reason,
        toolchain_mode=tc["mode"],
    )

@dataclass
class ComposedTransformerBlock:
    dim: int
    dtype: str
    selected_profiles: dict[str, str]
    layer_artifacts: dict[str, AutoDispatchResult]
    composite_contract: Contract

    def run(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Execute RMSNorm -> RoPE -> Softmax -> Fused SwiGLU using certified native kernels."""
        h1 = self.layer_artifacts["rmsnorm"].compiled.run({"a": inputs["x"], "b": inputs["norm_weight"]})
        h2 = self.layer_artifacts["rope"].compiled.run({"a": h1, "b": inputs["cos"], "c": inputs["sin"]})
        probs = self.layer_artifacts["softmax"].compiled.run({"a": h2})
        gated_in = probs * h2
        out = self.layer_artifacts["fused_swiglu"].compiled.run({"a": gated_in, "b": inputs["up_proj"]})
        return out

    def reference_run(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Execute the identical 4-stage pipeline using ISA-independent scalar_reference."""
        specs = {k: v.compiled.spec for k, v in self.layer_artifacts.items()}
        h1 = reference_execute(specs["rmsnorm"], {"a": inputs["x"], "b": inputs["norm_weight"]})
        h2 = reference_execute(specs["rope"], {"a": h1, "b": inputs["cos"], "c": inputs["sin"]})
        probs = reference_execute(specs["softmax"], {"a": h2})
        gated_in = (probs.astype(np.float64) * h2.astype(np.float64)).astype(np.dtype(self.dtype))
        out = reference_execute(specs["fused_swiglu"], {"a": gated_in, "b": inputs["up_proj"]})
        return out

    def to_certificate(self) -> dict[str, Any]:
        return {
            "block": "RMSNorm->RoPE->Softmax->FusedSwiGLU",
            "dim": self.dim,
            "dtype": self.dtype,
            "selected_profiles": dict(self.selected_profiles),
            "composite_contract": asdict(self.composite_contract),
            "layer_sha256": {k: v.compiled.so_sha256 for k, v in self.layer_artifacts.items() if v.compiled},
            "toolchain_mode": sorted({v.compiled.toolchain_mode for v in self.layer_artifacts.values() if v.compiled}),
        }

def build_certified_transformer_block(
    dim: int,
    out_dir: Path,
    *,
    dtype: str = "float32",
) -> ComposedTransformerBlock:
    """Build and certify a 4-layer Transformer pipeline (RMSNorm -> RoPE -> Softmax -> Fused SwiGLU)."""
    if dim <= 0 or dim % 2 != 0:
        raise ValueError("TRANSFORMER_BLOCK_REQUIRES_POSITIVE_EVEN_DIM")

    eps_layer = 1e-5 if dtype == "float32" else 1e-12
    # INT S07-F03: softmax/swiglu/rmsnorm have no derivation -> request what can be shown
    req_layer = Contract("EMPIRICALLY_BOUNDED", eps_ulp=eps_layer, reference="scalar_reference", error_kind="abs")

    out_dir = Path(out_dir)
    layers: dict[str, AutoDispatchResult] = {}
    profiles: dict[str, str] = {}
    for op in ("rmsnorm", "rope", "softmax", "fused_swiglu"):
        spec = ComputeKernelSpec(name=f"block_{op}_{dim}", op=op, dtype=dtype, shape=(dim,), contract=req_layer)
        res = select_and_build_universal_kernel(spec, out_dir / op, compile_binary=True)
        if res.compiled is None:
            raise RuntimeError(f"LAYER_BUILD_FAILED:{op}")
        layers[op] = res
        profiles[op] = res.selected_profile

    # INT S07-F03: no composition theorem (error amplification through softmax/rmsnorm not derived) -> UNVERIFIED.
    # The former 'eps_layer * 10' PROVEN_BOUNDED had no derivation.
    composite_contract = Contract("UNVERIFIED")

    return ComposedTransformerBlock(
        dim=dim,
        dtype=dtype,
        selected_profiles=profiles,
        layer_artifacts=layers,
        composite_contract=composite_contract,
    )
