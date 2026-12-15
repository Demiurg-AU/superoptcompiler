"""Stage 05 + Stage 06: Universal Compute Kernel with Transformer/LLM Ops (G01, G02, G03, G04, G07)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from runtime.hw.contracts import Contract, satisfies
from runtime.toolchain_contract import MODE_RESEARCH, STATUS_VERIFIED, evaluate_toolchain_contract, toolchain_mode

SUPPORTED_OPS = frozenset({
    "elementwise_add", "elementwise_mul", "fma", "dot_product", "matmul_2d",
    "silu", "rmsnorm", "rope", "softmax", "fused_swiglu",
})
SUPPORTED_DTYPES = frozenset({"uint64", "float32", "float64"})
SUPPORTED_PROFILES = frozenset({"scalar_reference", "scalar_c", "avx2_generic", "avx512_generic", "neon_generic"})
_FLOAT_ONLY_OPS = frozenset({"silu", "rmsnorm", "rope", "softmax", "fused_swiglu"})

@dataclass(frozen=True)
class ComputeKernelSpec:
    name: str
    op: str
    dtype: str
    shape: tuple[int, ...]
    contract: Contract
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if self.op not in SUPPORTED_OPS:
            raise ValueError(f"UNSUPPORTED_COMPUTE_OP:{self.op}")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"UNSUPPORTED_COMPUTE_DTYPE:{self.dtype}")
        if self.op in _FLOAT_ONLY_OPS and self.dtype == "uint64":
            raise ValueError(f"{self.op.upper()}_REQUIRES_FLOATING_DTYPE")
        if not self.shape or any(type(d) is not int or d < 0 for d in self.shape):
            raise ValueError(f"INVALID_COMPUTE_SHAPE:{self.shape}")
        if self.op == "matmul_2d" and len(self.shape) != 3:
            raise ValueError("MATMUL_2D_REQUIRES_MNK_SHAPE")
        if self.op != "matmul_2d" and len(self.shape) != 1:
            raise ValueError(f"{self.op.upper()}_REQUIRES_1D_SHAPE")
        if self.op == "rope" and (self.shape[0] % 2 != 0):
            raise ValueError("ROPE_REQUIRES_EVEN_DIMENSION")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "dtype": self.dtype,
           "shape": list(self.shape),
            "contract": asdict(self.contract),
        }

def reference_execute(spec: ComputeKernelSpec, inputs: dict[str, np.ndarray]) -> np.ndarray:
    dt = np.dtype(spec.dtype)
    if spec.op == "elementwise_add":
        return np.add(np.asarray(inputs["a"], dtype=dt), np.asarray(inputs["b"], dtype=dt), dtype=dt)
    if spec.op == "elementwise_mul":
        return np.multiply(np.asarray(inputs["a"], dtype=dt), np.asarray(inputs["b"], dtype=dt), dtype=dt)
    if spec.op == "fma":
        a = np.asarray(inputs["a"], dtype=dt)
        b = np.asarray(inputs["b"], dtype=dt)
        c = np.asarray(inputs["c"], dtype=dt)
        return np.add(np.multiply(a, b, dtype=dt), c, dtype=dt)
    if spec.op == "dot_product":
        a = np.asarray(inputs["a"], dtype=dt)
        b = np.asarray(inputs["b"], dtype=dt)
        if a.size == 0:
            return np.zeros((1,), dtype=dt)
        acc = dt.type(0)
        for i in range(a.size):
            acc = dt.type(acc + dt.type(a[i] * b[i]))
        return np.array([acc], dtype=dt)
    if spec.op == "silu":
        x = np.asarray(inputs["a"], dtype=dt)
        return (x / (dt.type(1.0) + np.exp(-x))).astype(dt)
    if spec.op == "fused_swiglu":
        gate = np.asarray(inputs["a"], dtype=dt)
        up = np.asarray(inputs["b"], dtype=dt)
        silu_g = gate / (dt.type(1.0) + np.exp(-gate))
        return (silu_g * up).astype(dt)
    if spec.op == "rmsnorm":
        x = np.asarray(inputs["a"], dtype=dt)
        w = np.asarray(inputs["b"], dtype=dt)
        if x.size == 0:
            return np.zeros((0,), dtype=dt)
        eps = float(spec.metadata.get("eps", 1e-6))
        ms = float(np.mean(x.astype(np.float64) ** 2))
        scale = 1.0 / np.sqrt(ms + eps)
        return (x.astype(np.float64) * scale * w.astype(np.float64)).astype(dt)
    if spec.op == "rope":
        x = np.asarray(inputs["a"], dtype=dt)
        cos = np.asarray(inputs["b"], dtype=dt)
        sin = np.asarray(inputs["c"], dtype=dt)
        out = np.zeros_like(x, dtype=dt)
        half = x.size // 2
        for i in range(half):
            x0, x1 = float(x[2 * i]), float(x[2 * i + 1])
            c_v, s_v = float(cos[i]), float(sin[i])
            out[2 * i] = dt.type(x0 * c_v - x1 * s_v)
            out[2 * i + 1] = dt.type(x0 * s_v + x1 * c_v)
        return out
    if spec.op == "softmax":
        x = np.asarray(inputs["a"], dtype=dt)
        if x.size == 0:
            return np.zeros((0,), dtype=dt)
        x64 = x.astype(np.float64)
        from verifier.rigorous_exp import exp_reference          # C-16: verified enclosure, no exp-accuracy premise
        ex = exp_reference(x64 - np.max(x64))
        return (ex / np.sum(ex)).astype(dt)
    if spec.op == "matmul_2d":
        m, n, k = spec.shape
        a = np.asarray(inputs["a"], dtype=dt).reshape(m, k)
        b = np.asarray(inputs["b"], dtype=dt).reshape(k, n)
        if m == 0 or n == 0 or k == 0:
            return np.zeros((m, n), dtype=dt)
        if spec.dtype == "uint64":
            out = np.zeros((m, n), dtype=np.uint64)
            for i in range(m):
                for p in range(k):
                    av6 = int(a[i, p])
                    for j in range(n):
                        out[i, j] = np.uint64((int(out[i, j]) + av6 * int(b[p, j])) & ((1 << 64) - 1))
            return out
        return (a @ b).astype(dt)
    raise ValueError(f"UNSUPPORTED_COMPUTE_OP:{spec.op}")

# INT S07-F03/F04: input domain of the certification sampler (compile_and_certify_kernel). Every derived
# bound below is conditional on it and states it.
CERT_DOMAIN = {
    "elementwise": {"a": 2.0, "b": 2.0, "c": 2.0},      # a in [-2,2], b in [0.2,2], c in [-2,2]
    "matmul_2d": {"a": 1.0, "b": 1.0},                   # uniform [-1,1]
    "rope": {"a": 2.0, "b": 1.0, "c": 1.0},              # x in [-2,2], cos/sin of angles
}
_U = {"float32": 2.0 ** -24, "float64": 2.0 ** -53}
_NO_DERIVATION = ("silu", "fused_swiglu", "softmax", "rmsnorm")


def _gamma(n: int, u: float) -> float:
    if n * u >= 1:
        return float("inf")
    return n * u / (1 - n * u)


def _libm_derivation(spec: "ComputeKernelSpec", profile: str | None) -> dict | None:
    """C-03: SiLU/SwiGLU by exhaustive enumeration, Softmax/RMSNorm analytically (runtime/numeric_bounds.py).
    Valid only on a machine whose characterization matches (glibc, libm sha256, CPU FMA, numpy)."""
    if spec.dtype != "float32":
        return None
    from fractions import Fraction as Fr
    from runtime import numeric_bounds as nb
    from runtime import numeric_characterization as ch
    n = 1
    for d in spec.shape:
        n *= d
    if spec.op in ("silu", "fused_swiglu"):
        profiles = [profile] if profile else ["avx512_generic", "avx2_generic", "scalar_c"]
        chars = [ch.load(spec.op, profile=p) for p in profiles]
        if any(c is None for c in chars):
            return None
        key = "max_abs_diff_kernel_vs_reference" if spec.op == "silu" else "max_swiglu_term"
        b = max(c[key] for c in chars)
        return {"bound": b, "theorem": f"exhaustive enumeration of all {chars[0]['inputs']} binary32 inputs in [-2, 2] "
                + ("(max |S_k - S_r|)" if spec.op == "silu" else "(max |b||S_k - S_r| + u|b|(|S_k| + |S_r|), b <= 2)"),
                "assumptions": ["same kernel binary (sha256)", "same libm/glibc/CPU FMA/numpy as the characterization",
                                "inputs a in [-2, 2]" + (", b in [0.2, 2]" if spec.op == "fused_swiglu" else "")],
                "requires_kernel_sha256": {c["profile"]: c["kernel_so_sha256"] for c in chars},
                "characterization": [c["conditions"] for c in chars][:1]}
    if spec.op == "softmax":
        c = ch.load("expf_rel_rig")                    # C-16: the expl-based characterization carries A-expl
        if c is None:
            return None
        r = nb.softmax_bound(n, Fr(float(c["max_rel_error"])), rigorous=True)
        return {"bound": float(r["bound"]) * (1 + 1e-12), "theorem": r["theorem"], "assumptions": r["assumptions"],
                "rho_expf": c["max_rel_error"], "characterization": [c["conditions"]]}
    if spec.op == "rmsnorm" and float(spec.metadata.get("eps", 1e-6)) == 1e-6:
        r = nb.rmsnorm_f64acc_bound(n)                       # C-11: kernel accumulates in binary64
        return {"bound": float(r["bound"]) * (1 + 1e-12), "theorem": r["theorem"], "assumptions": r["assumptions"]}
    return None


def derive_abs_bound(spec: "ComputeKernelSpec", profile: str | None = None) -> dict | None:
    """Proven absolute error bound of the emitted kernel vs reference_execute on CERT_DOMAIN, or None.
    Assumptions: IEEE-754 binary32/64, round-to-nearest-even, no fast-math, FTZ/DAZ off, no overflow
    (domains are small), libm not involved. Kernel and reference are both bounded against the exact value."""
    if spec.dtype not in _U:
        return None
    u = _U[spec.dtype]
    n_elems = 1
    for d in spec.shape:
        n_elems *= d
    assumptions = ["IEEE-754 round-to-nearest-even", "no -ffast-math, FTZ/DAZ off", "no overflow/underflow-induced loss beyond u",
                   f"inputs in the certification domain of {spec.op}"]
    if n_elems == 0 and spec.op != "dot_product":
        return {"bound": 0.0, "theorem": "empty: nothing computed", "assumptions": []}
    if spec.op in _NO_DERIVATION:
        return _libm_derivation(spec, profile)            # C-03
    if spec.op in ("elementwise_add", "elementwise_mul"):
        return {"bound": 0.0, "theorem": "kernel and reference perform the same single correctly rounded operation on identical operands",
                "assumptions": assumptions}
    if spec.op == "fma":
        dm = CERT_DOMAIN["elementwise"]
        p = dm["a"] * dm["b"]
        sm = p + dm["c"]
        return {"bound": u * (2 * sm + p) + u * u * p, "theorem": "|K-E| <= u|ab+c| (contracted) or two roundings; |R-E| <= u|ab| + u(|ab+c|+u|ab|)",
                "domain": dm, "assumptions": assumptions}
    if spec.op == "dot_product":
        n = spec.shape[0]
        if n == 0:
            return {"bound": 0.0, "theorem": "empty sum is 0 in kernel and reference", "assumptions": []}
        dm = CERT_DOMAIN["elementwise"]
        return {"bound": 2 * _gamma(n, u) * n * dm["a"] * dm["b"], "theorem": "Higham Thm 3.1: |fl(x.y)-x.y| <= gamma_n sum|x_i y_i| for any order, with or without FMA; kernel and reference",
                "domain": dm, "n": n, "assumptions": assumptions}
    if spec.op == "matmul_2d":
        m, nn, k = spec.shape
        if m == 0 or nn == 0 or k == 0:
            return {"bound": 0.0, "theorem": "empty or zero inner dimension: both produce zeros", "assumptions": []}
        dm = CERT_DOMAIN["matmul_2d"]
        return {"bound": 2 * _gamma(k, u) * k * dm["a"] * dm["b"], "theorem": "Higham Thm 3.1 per output entry (inner length k), kernel and reference (BLAS order)",
                "domain": dm, "k": k, "assumptions": assumptions}
    if spec.op == "rope":
        dm = CERT_DOMAIN["rope"]
        u64 = _U["float64"]
        g2 = _gamma(2, u)
        g2_64 = _gamma(2, u64)
        lin = 2 * dm["a"] * dm["b"]                      # |x0 c| + |x1 s| <= 2 Bx
        bound = g2 * lin + (u * (1 + g2_64) + g2_64) * lin
        return {"bound": bound, "theorem": "kernel: gamma_2(|x0 c|+|x1 s|); reference: float64 evaluation rounded to dtype",
                "domain": dm, "assumptions": assumptions}
    return None


def _c_type(dtype: str) -> str:
    return {"uint64": "uint64_t", "float32": "float", "float64": "double"}[dtype]

def emit_portable_c_kernel(spec: ComputeKernelSpec, symbol: str = "superopt_ukernel") -> str:
    ct = _c_type(spec.dtype)
    hdr = (
        "#include <stdint.h>\n#include <stddef.h>\n"
        "extern float expf(float);\nextern double exp(double);\n"
        "extern float sqrtf(float);\nextern double sqrt(double);\n\n"
    )
    fn_exp = "expf" if spec.dtype == "float32" else "exp"
    fn_sqrt = "sqrtf" if spec.dtype == "float32" else "sqrt"
    one = "1.0f" if spec.dtype == "float32" else "1.0"
    zero = "0.0f" if spec.dtype == "float32" else "0.0"

    if spec.op == "elementwise_add":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict b, {ct} * restrict out, size_t n) {{\n    for (size_t i = 0; i < n; ++i) {{ out[i] = a[i] + b[i]; }}\n}}\n"
    if spec.op == "elementwise_mul":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict b, {ct} * restrict out, size_t n) {{\n    for (size_t i = 0; i < n; ++i) {{ out[i] = a[i] * b[i]; }}\n}}\n"
    if spec.op == "fma":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict b, const {ct} * restrict c, {ct} * restrict out, size_t n) {{\n    for (size_t i = 0; i < n; ++i) {{ out[i] = a[i] * b[i] + c[i]; }}\n}}\n"
    if spec.op == "dot_product":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict b, {ct} * restrict out, size_t n) {{\n    {ct} acc = 0;\n    for (size_t i = 0; i < n; ++i) {{ acc += a[i] * b[i]; }}\n    out[0] = acc;\n}}\n"
    if spec.op == "silu":
        return hdr + f"void {symbol}(const {ct} * restrict a, {ct} * restrict out, size_t n) {{\n    for (size_t i = 0; i < n; ++i) {{ {ct} x = a[i]; out[i] = x / ({one} + {fn_exp}(-x)); }}\n}}\n"
    if spec.op == "fused_swiglu":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict b, {ct} * restrict out, size_t n) {{\n    for (size_t i = 0; i < n; ++i) {{ {ct} x = a[i]; out[i] = (x / ({one} + {fn_exp}(-x))) * b[i]; }}\n}}\n"
    if spec.op == "rmsnorm" and spec.dtype == "float32":
        # C-11: x^2 is exact in binary64; sum, mean, +eps, sqrt and 1/r in binary64; one rounding to float32 per
        # output. The float32 accumulator lost every square below half an ulp (counterexample in C-11 evidence).
        eps = repr(float(spec.metadata.get("eps", 1e-6)))
        return hdr + (f"void {symbol}(const float * restrict a, const float * restrict w, float * restrict out, size_t n) {{\n"
                      "    if (n == 0) return;\n    double ss = 0.0;\n"
                      "    for (size_t i = 0; i < n; ++i) { double x = (double)a[i]; ss += x * x; }\n"
                      f"    double scale = 1.0 / sqrt(ss / (double)n + {eps});\n"
                      "    for (size_t i = 0; i < n; ++i) { out[i] = (float)(((double)a[i] * scale) * (double)w[i]); }\n}\n")
    if spec.op == "rmsnorm":
        eps = float(spec.metadata.get("eps", 1e-6))
        eps_lit = f"{eps}f" if spec.dtype == "float32" else f"{eps}"
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict w, {ct} * restrict out, size_t n) {{\n    if (n == 0) return;\n    {ct} ss = {zero};\n    for (size_t i = 0; i < n; ++i) {{ ss += a[i] * a[i]; }}\n    {ct} scale = {one} / {fn_sqrt}(ss / ({ct})n + {eps_lit});\n    for (size_t i = 0; i < n; ++i) {{ out[i] = a[i] * scale * w[i]; }}\n}}\n"
    if spec.op == "rope":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict cos_t, const {ct} * restrict sin_t, {ct} * restrict out, size_t n) {{\n    size_t half = n / 2;\n    for (size_t i = 0; i < half; ++i) {{\n        {ct} x0 = a[2 * i], x1 = a[2 * i + 1], c = cos_t[i], s = sin_t[i];\n        out[2 * i] = x0 * c - x1 * s;\n        out[2 * i + 1] = x0 * s + x1 * c;\n    }}\n}}\n"
    if spec.op == "softmax":
        return hdr + f"void {symbol}(const {ct} * restrict a, {ct} * restrict out, size_t n) {{\n    if (n == 0) return;\n    {ct} mx = a[0];\n    for (size_t i = 1; i < n; ++i) {{ if (a[i] > mx) mx = a[i]; }}\n    {ct} sum = {zero};\n    for (size_t i = 0; i < n; ++i) {{ {ct} e = {fn_exp}(a[i] - mx); out[i] = e; sum += e; }}\n    for (size_t i = 0; i < n; ++i) {{ out[i] /= sum; }}\n}}\n"
    if spec.op == "matmul_2d":
        return hdr + f"void {symbol}(const {ct} * restrict a, const {ct} * restrict b, {ct} * restrict out, size_t m, size_t n, size_t k) {{\n    for (size_t i = 0; i < m * n; ++i) {{ out[i] = 0; }}\n    for (size_t i = 0; i < m; ++i) {{\n        for (size_t p = 0; p < k; ++p) {{\n            {ct} av = a[i * k + p];\n            for (size_t j = 0; j < n; ++j) {{\n                out[i * n + j] += av * b[p * n + j];\n            }}\n        }}\n    }}\n}}\n"
    raise ValueError(f"UNSUPPORTED_COMPUTE_OP:{spec.op}")

def _target_flags_for_profile(profile: str) -> list[str]:
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"UNKNOWN_TARGET_PROFILE: {profile}")
    if profile == "scalar_c":
        return ["-O2", "-fno-vectorize", "-fno-slp-vectorize"]
    if profile == "avx2_generic":
        return ["-O3", "-mavx2", "-mfma"]
    if profile == "avx512_generic":
        return ["-O3", "-mavx512f", "-mavx512vl", "-mavx512dq"]
    return ["-O2"]

@dataclass
class CompiledUniversalKernel:
    spec: ComputeKernelSpec
    profile: str
    symbol: str
    so_path: Path
    so_sha256: str
    certified_contract: Contract
    isa_markers: list[str]
    derivation: dict | None = None                      # S07-F03: the proof behind a PROVEN_BOUNDED, else None
    empirical: dict | None = None                       # observed error on the certification sample
    toolchain_mode: str = "VERIFIED_COMPATIBILITY"     # S07-F06: recorded with every certificate
    toolchain_identity: dict = field(default_factory=dict)
    research: bool = False                              # RESEARCH mode: non-certifying
    certificate: dict | None = None                     # C-15: runtime/certificate.py

    def run_certified(self, inputs: dict[str, np.ndarray], hw=None) -> np.ndarray:
        """C-15: run only under a VALID certificate (every bound item recomputed);
        C-16: and only on inputs inside the certified domain (a bound proven there says nothing elsewhere)."""
        ok, why = check_domain(self.spec, inputs)
        if not ok:
            raise ValueError(f"DOMAIN_VIOLATION:{why}")
        from runtime.certificate import verify
        v = verify(self, hw)
        if v["status"] != "VALID":
            raise RuntimeError(f"CERTIFICATE_{v['status']}:{','.join(v['mismatch'])}")
        from runtime import fpenv                        # C-22: the bound's premises hold in THIS thread
        ok, why = fpenv.check()
        if not ok:
            raise RuntimeError(f"NUMERIC_MODE_VIOLATION:{why}")
        return self.run(inputs)

    def run(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        # C-09 + C-14: load exactly the certified bytes (sealed memfd snapshot, by digest) - never the path again:
        # no check-then-load race, and no stale library that an earlier run mapped at the same path
        from runtime.verified_library import load_verified
        try:
            lib = load_verified(str(self.so_path), self.so_sha256)
        except RuntimeError as e:
            if "BACKEND_INTEGRITY_FAILURE" not in str(e):
                raise
            actual = hashlib.sha256(Path(self.so_path).read_bytes()).hexdigest()
            raise RuntimeError(f"TOOLCHAIN_DRIFT:ARTIFACT_TAMPERED:{self.so_sha256}!={actual}") from None
        dt = np.dtype(self.spec.dtype)
        c_ptr = ctypes.POINTER({"uint64": ctypes.c_uint64, "float32": ctypes.c_float, "float64": ctypes.c_double}[self.spec.dtype])
        fn = getattr(lib, self.symbol)
        fn.restype = None

        if self.spec.op in ("elementwise_add", "elementwise_mul", "dot_product", "fused_swiglu", "rmsnorm"):
            n = self.spec.shape[0]
            a = np.ascontiguousarray(inputs["a"], dtype=dt)
            b = np.ascontiguousarray(inputs["b"], dtype=dt)
            out_len = 1 if self.spec.op == "dot_product" else n
            out = np.zeros((out_len,), dtype=dt)
            fn.argtypes = [c_ptr, c_ptr, c_ptr, ctypes.c_size_t]
            fn(a.ctypes.data_as(c_ptr), b.ctypes.data_as(c_ptr), out.ctypes.data_as(c_ptr), n)
            return out
        if self.spec.op in ("fma", "rope"):
            n = self.spec.shape[0]
            a = np.ascontiguousarray(inputs["a"], dtype=dt)
            b = np.ascontiguousarray(inputs["b"], dtype=dt)
            c = np.ascontiguousarray(inputs["c"], dtype=dt)
            out = np.zeros((n,), dtype=dt)
            fn.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, ctypes.c_size_t]
            fn(a.ctypes.data_as(c_ptr), b.ctypes.data_as(c_ptr), c.ctypes.data_as(c_ptr), out.ctypes.data_as(c_ptr), n)
            return out
        if self.spec.op in ("silu", "softmax"):
            n = self.spec.shape[0]
            a = np.ascontiguousarray(inputs["a"], dtype=dt)
            out = np.zeros((n,), dtype=dt)
            fn(a.ctypes.data_as(c_ptr), out.ctypes.data_as(c_ptr), n)
            return out
        if self.spec.op == "matmul_2d":
            m, n, k = self.spec.shape
            a = np.ascontiguousarray(inputs["a"], dtype=dt).reshape(m, k)
            b = np.ascontiguousarray(inputs["b"], dtype=dt).reshape(k, n)
            out = np.zeros((m, n), dtype=dt)
            fn.argtypes = [c_ptr, c_ptr, c_ptr, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
            fn(a.ctypes.data_as(c_ptr), b.ctypes.data_as(c_ptr), out.ctypes.data_as(c_ptr), m, n, k)
            return out
        raise ValueError(f"UNSUPPORTED_COMPUTE_OP:{self.spec.op}")

def check_domain(spec: "ComputeKernelSpec", inputs: dict) -> tuple[bool, str]:
    """C-16: finite inputs within CERT_DOMAIN (magnitudes) for float kernels; integers are exact everywhere."""
    if spec.dtype == "uint64":
        return True, "exact"
    dm = CERT_DOMAIN["matmul_2d" if spec.op == "matmul_2d" else "rope" if spec.op == "rope" else "elementwise"]
    for name, arr in inputs.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.size and not np.all(np.isfinite(a)):
            return False, f"{name}:NON_FINITE"
        lim = dm.get(name)
        if lim is not None and a.size and float(np.max(np.abs(a))) > lim:
            return False, f"{name}:|x|>{lim}"
    return True, "OK"


_HOST_E_MACHINE = {"x86_64": 62, "aarch64": 183, "riscv64": 243}


def elf_matches_host(path) -> tuple[bool, str]:
    """C-14: ELF64, little-endian, e_machine of this host (read from the header, nothing executed)."""
    import platform
    h = Path(path).read_bytes()[:20]
    if len(h) < 20 or h[:4] != b"\x7fELF":
        return False, "NOT_ELF"
    if h[4] != 2:
        return False, f"ELFCLASS{32 if h[4] == 1 else h[4]}"
    if h[5] != 1:
        return False, "BIG_ENDIAN"
    mach = int.from_bytes(h[18:20], "little")
    want = _HOST_E_MACHINE.get(platform.machine())
    return (mach == want), f"E_MACHINE:{mach}!={want}" if mach != want else "OK"


def compile_and_certify_kernel(spec: ComputeKernelSpec, out_dir: Path, *, profile: str = "avx512_generic", seed: int = 202605,
                               hw=None) -> CompiledUniversalKernel:
    mode = toolchain_mode()
    tc = evaluate_toolchain_contract(mode=mode)
    clang_info = tc["tools"]["clang"]
    if clang_info["status"] != STATUS_VERIFIED:
        raise RuntimeError(f"TOOLCHAIN_NOT_READY:{clang_info['reason']}")
    symbol = f"superopt_{spec.op}_{profile}"
    source = emit_portable_c_kernel(spec, symbol=symbol)
    flags = _target_flags_for_profile(profile)
    # C-14: content-addressed build directory (source + flags + compiler identity): a later build with other
    # source never overwrites an earlier certified artifact; the file name stays (generator contracts match it)
    key = hashlib.sha256("\0".join([source, *flags, clang_info.get("sha256") or ""]).encode()).hexdigest()[:16]
    out_dir = Path(out_dir) / key
    out_dir.mkdir(parents=True, exist_ok=True)
    c_file = out_dir / f"{symbol}.c"
    so_file = out_dir / f"{symbol}.so"
    from runtime.certificate import atomic_write                   # C-15: no partial file is ever visible
    atomic_write(c_file, source.encode())
    import tempfile as _tf
    fd, tmp_so = _tf.mkstemp(prefix=f".{so_file.name}.", dir=out_dir)
    os.close(fd)
    try:
        subprocess.run([clang_info["resolved_path"], *flags, "-fPIC", "-shared", str(c_file), "-lm", "-o", tmp_so], check=True, capture_output=True, text=True)
        os.replace(tmp_so, so_file)
    finally:
        if os.path.exists(tmp_so):
            os.unlink(tmp_so)
    isa_markers: list[str] = []
    objdump_info = tc["tools"]["llvm-objdump"]
    if objdump_info["status"] == STATUS_VERIFIED:
        dis = subprocess.run([objdump_info["resolved_path"], "-d", str(so_file)], capture_output=True, text=True, check=False)
        asm = dis.stdout.lower()
        if "%zmm" in asm:
            isa_markers.append("zmm")
        if "%ymm" in asm:
            isa_markers.append("ymm")
    rng = np.random.default_rng(seed)
    dt = np.dtype(spec.dtype)
    if spec.op == "matmul_2d":
        m, n, k = spec.shape
        if spec.dtype == "uint64":
            inputs = {"a": rng.integers(0, 1000, size=(m, k), dtype=np.uint64), "b": rng.integers(0, 1000, size=(k, n), dtype=np.uint64)}
        else:
            inputs = {"a": rng.uniform(-1.0, 1.0, size=(m, k)).astype(dt), "b": rng.uniform(-1.0, 1.0, size=(k, n)).astype(dt)}
    elif spec.op == "rope":
        n = spec.shape[0]
        half = n // 2
        angles = rng.uniform(-3.14, 3.14, size=(half,))
        inputs = {"a": rng.uniform(-2.0, 2.0, size=(n,)).astype(dt), "b": np.cos(angles).astype(dt), "c": np.sin(angles).astype(dt)}
    else:
        n = spec.shape[0]
        if spec.dtype == "uint64":
            inputs = {"a": rng.integers(0, 1 << 30, size=(n,), dtype=np.uint64), "b": rng.integers(0, 1 << 30, size=(n,), dtype=np.uint64), "c": rng.integers(0, 1 << 30, size=(n,), dtype=np.uint64)}
        else:
            inputs = {"a": rng.uniform(-2.0, 2.0, size=(n,)).astype(dt), "b": rng.uniform(0.2, 2.0, size=(n,)).astype(dt), "c": rng.uniform(-2.0, 2.0, size=(n,)).astype(dt)}
    ref_out = reference_execute(spec, inputs)
    so_sha = hashlib.sha256(so_file.read_bytes()).hexdigest()
    abi_ok, abi_why = elf_matches_host(so_file)                      # C-14: never execute a foreign ABI
    if not abi_ok:
        from runtime.hw.dispatch import BackendRefused
        raise BackendRefused(f"ABI_MISMATCH:{profile}:{abi_why}")
    # INT S07-F05: never execute code the host cannot run (SIGILL); refuse safely instead
    from runtime.hw.dispatch import BackendRefused
    from runtime.universal_dispatch import host_can_execute
    ok_host, why_host = host_can_execute(profile, hw)
    if not ok_host:
        raise BackendRefused(f"HOST_CANNOT_EXECUTE_PROFILE:{profile}:" + ";".join(why_host))
    provisional = CompiledUniversalKernel(spec=spec, profile=profile, symbol=symbol, so_path=so_file, so_sha256=so_sha, certified_contract=Contract("CONTRACT_UNRESOLVED"), isa_markers=isa_markers)
    got_out = provisional.run(inputs)
    if spec.dtype == "uint64":
        if not np.array_equal(got_out, ref_out):
            raise AssertionError(f"UNIVERSAL_KERNEL_BIT_MISMATCH:{spec.name}:{profile}")
        cert = Contract("BIT_EXACT@cross", cross_backends=frozenset({"scalar_reference", profile}))
    else:
        # INT S07-F03/F04: absolute error, said so; PROVEN only with a derivation
        max_abs = float(np.max(np.abs(got_out.astype(np.float64) - ref_out.astype(np.float64)))) if got_out.size else 0.0
        eps = 1e-5 if spec.dtype == "float32" else 1e-12
        der = derive_abs_bound(spec, profile)
        need = (der or {}).get("requires_kernel_sha256")
        if need is not None and need.get(profile) != so_sha:      # C-03: an exhaustive proof covers one binary only
            der = None
        provisional.derivation = der
        provisional.empirical = {"max_abs_error": max_abs, "seed": seed, "samples": int(got_out.size), "tolerance": eps}
        if der is not None:
            if max_abs > der["bound"]:
                raise AssertionError(f"PROVEN_BOUND_VIOLATED:{spec.name}:{profile}:{max_abs}>{der['bound']}")
            want = spec.contract
            stated = want.eps_ulp if (want is not None and want.mode.endswith("BOUNDED") and want.error_kind == "abs"
                                      and want.eps_ulp is not None and der["bound"] <= want.eps_ulp) else der["bound"]
            cert = Contract("PROVEN_BOUNDED", eps_ulp=stated, reference="scalar_reference", error_kind="abs")
            # C-03: a proven bound looser than an EMPIRICAL request must not block the empirical certificate
            if (want is not None and want.mode == "EMPIRICALLY_BOUNDED" and not satisfies(cert, want)[0]
                    and max_abs <= eps):
                cert = Contract("EMPIRICALLY_BOUNDED", eps_ulp=eps, reference="scalar_reference", error_kind="abs")
        else:
            if max_abs > eps:
                raise AssertionError(f"UNIVERSAL_KERNEL_BOUND_EXCEEDED:{spec.name}:{profile}:{max_abs}>{eps}")
            cert = Contract("EMPIRICALLY_BOUNDED", eps_ulp=eps, reference="scalar_reference", error_kind="abs")
    ok, why = satisfies(cert, spec.contract)
    if not ok:
        raise ValueError(f"CONTRACT_NOT_SATISFIED:{why}")
    provisional.toolchain_mode = mode
    provisional.toolchain_identity = {k: {"sha256": tc["tools"][k]["sha256"], "identity": tc["tools"][k]["identity"],
                                          "fitness": (tc["tools"][k]["fitness"] or {}).get("status")}
                                      for k in ("clang", "llvm-objdump") if tc["tools"][k]["sha256"]}
    if mode == MODE_RESEARCH:                    # S07-F06: research output never certifies
        provisional.research = True
        provisional.certified_contract = Contract("UNVERIFIED")
        return provisional
    provisional.certified_contract = cert
    from runtime import certificate as _cert                       # C-15
    if hw is None:
        from runtime.hw.discovery import discover
        hw = discover()
    provisional.certificate = _cert.build(provisional, source=source, ir=_cert.emit_ir(clang_info["resolved_path"], source, flags),
                                          flags=flags, clang=clang_info, hw=hw, tc_mode=mode)
    _cert.save(provisional, out_dir)
    return provisional
