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
import re
import os
import shutil
import subprocess
import tempfile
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

# INT S07-F02: vector ISA by operands, arithmetic only (loads/stores/moves/dups alone do not count)
_NEON_ARITH = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2} ?){4}\s+(f?(add|sub|mul|div|mla|mls|max|min|maxnm|minnm|addp|neg|abs|sqrt|recpe|rsqrte|cvt\w*)|"
                         r"(add|sub|mul|mla|mls|and|orr|eor|smax|smin|umax|umin|addp|neg|abs))\s+v\d+\.(16b|8b|8h|4h|4s|2s|2d)\b", re.M)
_RVV_ARITH = re.compile(r"\b(vf(add|sub|mul|div|macc|nmacc|msac|nmsac|madd|nmadd|msub|nmsub|max|min|sqrt|rsub|red\w*|wred\w*|ncvt\S*|cvt\S*)|"
                        r"v(add|sub|mul|macc|madd|and|or|xor|max|min|red\w*))\.(vv|vf|vx|vs|vi|v)\s+v\d+", re.M)
_EXEC_TRIPLE_ARCH = {"aarch64-linux-gnu": "aarch64", "riscv64-linux-gnu": "riscv64"}
_LIBM_OPS = {"silu", "fused_swiglu", "softmax", "rmsnorm"}


def vector_arith_markers(target: str, asm: str) -> list[str]:
    rx = _NEON_ARITH if target.startswith("aarch64") else _RVV_ARITH
    out = []
    for line in asm.splitlines():
        if rx.search(line):
            parts = line.split("\t")
            out.append(" ".join(x.strip() for x in parts[2:]) if len(parts) > 2 else line.strip())
    return out


_START = r"""
typedef unsigned long size_t;
void *memset(void *d, int c, size_t n){ unsigned char *p = d; while (n--) *p++ = (unsigned char)c; return d; }
void *memcpy(void *d, const void *s, size_t n){ unsigned char *p = d; const unsigned char *q = s; while (n--) *p++ = *q++; return d; }
static long sc3(long nr, long a, long b, long c){
#if defined(__aarch64__)
  register long x8 __asm__("x8") = nr; register long x0 __asm__("x0") = a; register long x1 __asm__("x1") = b; register long x2 __asm__("x2") = c;
  __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory"); return x0;
#elif defined(__riscv)
  register long a7 __asm__("a7") = nr; register long a0 __asm__("a0") = a; register long a1 __asm__("a1") = b; register long a2 __asm__("a2") = c;
  __asm__ volatile("ecall" : "+r"(a0) : "r"(a7), "r"(a1), "r"(a2) : "memory"); return a0;
#endif
}
"""


def _c_array(name: str, arr: np.ndarray, ct: str) -> str:
    vals = ", ".join(repr(float(v)) + ("f" if ct == "float" else "") for v in arr.ravel()) or "0"
    return f"static {ct} {name}[{max(arr.size, 1)}] = {{{vals}}};\n"


def _inputs_and_call(spec: ComputeKernelSpec, seed: int = 707):
    """Deterministic inputs (certification domains) and the C call expression for kernel `k`."""
    ct = "float" if spec.dtype == "float32" else "double"
    dt = np.dtype(spec.dtype)
    rng = np.random.default_rng(seed)
    if spec.op == "matmul_2d":
        m, n, k = spec.shape
        inputs = {"a": rng.uniform(-1, 1, (m, k)).astype(dt), "b": rng.uniform(-1, 1, (k, n)).astype(dt)}
        n_out, call = m * n, f"k(a, b, out, {m}, {n}, {k});"
    elif spec.op == "rope":
        n = spec.shape[0]
        ang = rng.uniform(-3.14, 3.14, n // 2)
        inputs = {"a": rng.uniform(-2, 2, n).astype(dt), "b": np.cos(ang).astype(dt), "c": np.sin(ang).astype(dt)}
        n_out, call = n, f"k(a, b, c, out, {n});"
    else:
        n = spec.shape[0]
        inputs = {"a": rng.uniform(-2, 2, n).astype(dt), "b": rng.uniform(0.2, 2, n).astype(dt), "c": rng.uniform(-2, 2, n).astype(dt)}
        args = {"fma": "a, b, c, out", "dot_product": "a, b, out", "softmax": "a, out", "silu": "a, out"}.get(spec.op, "a, b, out")
        n_out, call = (1 if spec.op == "dot_product" else n), f"k({args}, {n});"
    return ct, dt, inputs, n_out, call


def native_execute_and_compare(spec: ComputeKernelSpec, target: str, work: Path, seed: int = 707) -> tuple[str, str, dict]:
    """C-08: NATIVE execution on a host of the target architecture (no emulator). On any other host:
    ABSTAIN NOT_TESTED:HOST_ARCH_MISMATCH - never an emulated result presented as native."""
    import platform
    from runtime.universal_kernel import derive_abs_bound
    cfg = CROSS_TARGETS[target]
    want = _EXEC_TRIPLE_ARCH[cfg["triple"]]
    host = platform.machine()
    if host != want:
        return "ABSTAIN", f"NOT_TESTED:HOST_ARCH_MISMATCH:{host}!={want}", {}
    if spec.op in ("silu", "fused_swiglu", "softmax") or spec.dtype not in ("float32", "float64"):
        return "ABSTAIN", f"NOT_TESTED:NATIVE_BOUND_NOT_DERIVED:{spec.op}", {}
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        return "ABSTAIN", f"{STATUS_MISSING}:CC_MISSING", {}
    ct, dt, inputs, n_out, call = _inputs_and_call(spec, seed)
    work.mkdir(parents=True, exist_ok=True)
    (work / "kern.c").write_text(emit_portable_c_kernel(spec, symbol="k"))
    sig = re.search(r"void k\([^)]*\)", (work / "kern.c").read_text()).group(0)
    main = "#include <stdio.h>\n#include <stddef.h>\n#include <stdint.h>\n" + sig + ";\n"
    for nm in ("a", "b", "c"):
        main += _c_array(nm, inputs.get(nm, np.zeros(1, dt)), ct)
    main += f"static {ct} out[{max(n_out, 1)}];\n"
    main += "int main(void){ " + call + " fwrite(out, sizeof(out), 1, stdout); return 0; }\n"
    (work / "main.c").write_text(main)
    exe = work / "native.elf"
    flags = [f for f in cfg["cflags"] if not f.startswith("-mabi")]
    r = subprocess.run([cc, *flags, str(work / "main.c"), str(work / "kern.c"), "-o", str(exe), "-lm"], capture_output=True, text=True)
    if r.returncode != 0:
        return "ABSTAIN", "NOT_TESTED:BUILD_FAILED:" + (r.stderr.splitlines() or ["?"])[0][:160], {}
    run = subprocess.run([str(exe)], capture_output=True, timeout=300)
    if run.returncode != 0:
        return "NATIVE_EXECUTED_MISMATCH", f"RC:{run.returncode}", {}
    got = np.frombuffer(run.stdout, dtype=dt)[:n_out]
    ref = np.asarray(reference_execute(spec, inputs), dtype=np.float64).ravel()[:n_out]
    err = float(np.max(np.abs(got.astype(np.float64) - ref))) if n_out else 0.0
    der = derive_abs_bound(spec)
    if der is None:
        return "ABSTAIN", f"NOT_TESTED:NO_PROVEN_BOUND:{spec.op}", {"max_abs_error": err}
    detail = {"max_abs_error": err, "bound": der["bound"], "bound_basis": "PROVEN_DERIVATION", "elements": int(n_out),
              "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "execution": "NATIVE", "host": host}
    if got.size != n_out or not err <= der["bound"]:
        return "NATIVE_EXECUTED_MISMATCH", f"MAX_ABS_ERROR:{err}>{der['bound']}", detail
    return "NATIVE_EXECUTED_MATCH", f"PROVEN_DERIVATION:{err}<={der['bound']}", detail


def qemu_execute_and_compare(spec: ComputeKernelSpec, target: str, cfg: dict, clang: str, qemu_path: str,
                             work: Path, seed: int = 707) -> tuple[str, str, dict]:
    """INT S07-F01: really run the kernel on the target ISA under qemu-user and compare with the host reference."""
    from runtime.universal_kernel import derive_abs_bound
    if spec.dtype not in TARGET_DTYPES:
        return "ABSTAIN", f"NOT_TESTED:TARGET_DTYPE_UNSUPPORTED:{spec.dtype}", {}
    ld = evaluate_toolchain_contract(mode=toolchain_mode())["tools"]["ld.lld"]     # C22-NR: contracted linker only
    if ld["status"] != STATUS_VERIFIED or (ld.get("fitness") or {}).get("status") != "FIT":
        return "ABSTAIN", (ld.get("reason") if ld["status"] != STATUS_VERIFIED else
                           f"{STATUS_MISSING}:LD_LLD_FITNESS:{(ld.get('fitness') or {}).get('status')}"), {}
    ct, dt, inputs, n_out, call = _inputs_and_call(spec, seed)
    if spec.op in _LIBM_OPS:                         # C-08: hosted static link against the TARGET sysroot libm
        return _hosted_execute(spec, cfg, clang, qemu_path, work, inputs, n_out, call, dt, ct)
    kern = emit_portable_c_kernel(spec, symbol="k").replace("#include <stdint.h>\n#include <stddef.h>\n", "")
    src = _START + "typedef unsigned long uint64_t;\n" + kern.replace("size_t", "unsigned long")
    for nm in ("a", "b", "c"):
        src += _c_array(nm, inputs.get(nm, np.zeros(1, dt)), ct)
    src += f"static {ct} out[{max(n_out, 1)}];\n"
    src += "void _start(void){ " + call + f" sc3(64, 1, (long)out, (long)sizeof(out)); sc3(93, 0, 0, 0); for(;;); }}\n"
    work.mkdir(parents=True, exist_ok=True)
    (work / "run.c").write_text(src)
    exe = work / "run.elf"
    cc = subprocess.run([clang, f"--target={cfg['triple']}", *cfg["cflags"], "-ffreestanding", "-fno-builtin", "-nostdlib",
                         "-static", "-fuse-ld=lld", f"--ld-path={ld['resolved_path']}", "-fno-stack-protector",
                         str(work / "run.c"), "-o", str(exe)],
                        capture_output=True, text=True)
    if cc.returncode != 0:
        return "ABSTAIN", "NOT_TESTED:LINK_FAILED:" + (cc.stderr.splitlines() or ["?"])[0][:160], {}
    r = subprocess.run([qemu_path, str(exe)], capture_output=True, timeout=120)
    if r.returncode != 0:
        return "QEMU_EXECUTED_MISMATCH", f"QEMU_RC:{r.returncode}", {}
    got = np.frombuffer(r.stdout, dtype=dt)[:n_out]
    ref = np.asarray(reference_execute(spec, inputs), dtype=dt).ravel()[:n_out]
    err = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) if n_out else 0.0
    der = derive_abs_bound(spec)
    if der is None:                                   # C22-NR: no empirical tolerance can certify a target run
        return "ABSTAIN", f"NOT_TESTED:TARGET_BOUND_NOT_DERIVED:{spec.op}:{spec.dtype}", {"max_abs_error": err}
    bound, basis = der["bound"], "PROVEN_DERIVATION"
    detail = {"max_abs_error": err, "bound": bound, "bound_basis": basis, "elements": int(n_out),
              "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "qemu": qemu_path,
              "linker": {"path": ld["resolved_path"], "sha256": ld.get("sha256"), "banner": ld.get("version_banner")}}
    if got.size != n_out or not err <= bound:
        return "QEMU_EXECUTED_MISMATCH", f"MAX_ABS_ERROR:{err}>{bound}", detail
    return "QEMU_EXECUTED_MATCH", f"{basis}:{err}<={bound}", detail


TARGET_DTYPES = ("float32", "float64")
_SQRT_INSN = {"aarch64-linux-gnu": re.compile(r"\bfsqrt\s+d\d+"), "riscv64-linux-gnu": re.compile(r"\bfsqrt\.d\b")}


def target_bound_or_refusal(spec: ComputeKernelSpec, triple: str) -> tuple[dict | None, str | None]:
    """C-08 + C22-NR: error bound valid for a run on `triple` - never from a host characterization - or exactly one
    refusal reason: TARGET_DTYPE_UNSUPPORTED (dtype outside the target derivations), TARGET_LIBM_UNCHARACTERIZED
    (the derivation needs a characterization of the TARGET libm that is missing / invalid for the current target
    conditions), TARGET_BOUND_NOT_DERIVED (no derivation for this op/dtype/parameters)."""
    from fractions import Fraction as Fr

    from runtime import numeric_bounds as nb
    from runtime import numeric_characterization as ch
    n = 1
    for d in spec.shape:
        n *= d
    if spec.dtype not in TARGET_DTYPES:
        return None, "TARGET_DTYPE_UNSUPPORTED"
    eps = float(spec.metadata.get("eps", 1e-6))
    if spec.op == "rmsnorm":
        if eps != 1e-6:
            return None, "TARGET_BOUND_NOT_DERIVED"
        if spec.dtype == "float32":
            r = nb.rmsnorm_f64acc_bound(n)              # libm-free: needs only correctly rounded sqrt (IEEE-754)
            return {"bound": float(r["bound"]) * (1 + 1e-12), "basis": "PROVEN_DERIVATION", "theorem": r["theorem"]}, None
        r = nb.rmsnorm_f64_bound(n)                     # C22-NR; sqrt precondition is checked on the executable
        return {"bound": float(r["bound"]) * (1 + 1e-12), "basis": "PROVEN_DERIVATION", "theorem": r["theorem"],
                "assumptions": r["assumptions"], "requires": ["HARDWARE_SQRT"], "reference": "ENCLOSURE"}, None
    if spec.op == "softmax":
        if spec.dtype == "float32":
            c = ch.load_target("expf_rel", triple)
            if c is None:
                return None, "TARGET_LIBM_UNCHARACTERIZED"
            r = nb.softmax_bound(n, Fr(float(c["max_rel_error"])))
            return {"bound": float(r["bound"]) * (1 + 1e-12), "basis": "BOUND_CONDITIONAL:A-EXP64",   # C-16: not proven
                    "theorem": r["theorem"], "rho_expf_target": c["max_rel_error"],
                    "assumptions": ["A-EXP64 (" + c["assumption_A_EXP64"]["status"] + ")"],
                    "characterization_key": ch.target_key(c["conditions"])}, None
        c = ch.load_target("exp_rel_f64", triple)       # C22-NR: falsification sample of A-EXP64 on THIS target
        if c is None:
            return None, "TARGET_LIBM_UNCHARACTERIZED"
        if not float(c["max_rel_error_upper"]) <= float(nb.A_EXP64):
            return None, "TARGET_BOUND_NOT_DERIVED"     # the premise is falsified on this target
        r = nb.softmax_f64_bound(n)
        return {"bound": float(r["bound"]) * (1 + 1e-12), "basis": "BOUND_CONDITIONAL:A-EXP64",
                "theorem": r["theorem"], "assumptions": ["A-EXP64 (PLAUSIBLE_UNVERIFIED; target sample max rel "
                                                         f"{c['max_rel_error_upper']:.3e} over {c['inputs']} inputs)"],
                "characterization_key": ch.target_key(c["conditions"]), "reference": "ENCLOSURE",
                "domain_check": "max - min <= 4"}, None
    return None, "TARGET_BOUND_NOT_DERIVED"


def target_bound(spec: ComputeKernelSpec, triple: str) -> dict | None:
    """C-08: error bound valid for a run on `triple` (never the host libm characterization); None if refused."""
    return target_bound_or_refusal(spec, triple)[0]


def hardware_sqrt_reached(exe: Path, triple: str, objdump: str) -> tuple[bool, str]:
    """C22-NR: in the LINKED executable, every function reachable from `sqrt` by direct calls/branches (depth <= 4)
    is searched: the hardware square-root instruction (IEEE-754 correctly rounded by the ISA) must be there and no
    floating-point arithmetic other than it (a software sqrt would need fmul/fadd/fdiv/fmadd)."""
    dis = subprocess.run([objdump, "-d", "--no-show-raw-insn", str(exe)], capture_output=True, text=True).stdout
    funcs: dict[str, list[str]] = {}
    at: dict[int, str] = {}
    cur = None
    for line in dis.splitlines():
        m = re.match(r"^([0-9a-f]+) <([^>]+)>:", line)
        if m:
            cur = m.group(2)
            funcs[cur] = []
            at[int(m.group(1), 16)] = cur
        elif cur and line.strip():
            funcs[cur].append(line.split(":", 1)[-1].strip())
    # the kernel calls `sqrt`; the disassembler may print an alias (sqrtf64, __sqrt) at that address
    syms = subprocess.run([objdump, "-t", str(exe)], capture_output=True, text=True).stdout
    m = re.search(r"^([0-9a-f]+)\s.*\bF\s+\.text\s+[0-9a-f]+\s+sqrt$", syms, re.M)
    start = at.get(int(m.group(1), 16)) if m else None
    if start is None:
        return False, "NO_SQRT_SYMBOL"
    arith = re.compile(r"^(fmul|fadd|fsub|fdiv|fmadd|fmsub|fnmadd|fnmsub|frsqrt|frecp)")
    seen, todo, found = set(), [start], False
    while todo:
        f = todo.pop()
        if f in seen or f not in funcs or len(seen) > 8:
            continue
        seen.add(f)
        for ins in funcs[f]:
            if _SQRT_INSN[triple].search(ins):
                found = True
            if arith.match(ins.split()[0] if ins.split() else ""):
                return False, f"FP_ARITHMETIC_IN_SQRT_PATH:{f}:{ins[:40]}"
            m = re.search(r"<([A-Za-z_][\w.]*)(?:\+0x[0-9a-f]+)?>", ins)
            if m and re.match(r"^(bl|b|j|jal|call|tail)\b", ins):
                todo.append(m.group(1))
    return (True, "HARDWARE_SQRT:" + ",".join(sorted(seen))) if found else (False, "NO_HARDWARE_SQRT_INSTRUCTION")


def enclosure_reference(spec: ComputeKernelSpec, inputs: dict) -> tuple[np.ndarray, float]:
    """C22-NR: rigorous reference for binary64 rmsnorm/softmax target cells: (midpoints, max relative half-width).
    rmsnorm: exact rationals, sqrt by Decimal(60) with directed margins. softmax: mpmath interval exp, prec 200."""
    from fractions import Fraction as Fr

    from runtime import numeric_bounds as nb
    a = [Fr(float(x)) for x in np.asarray(inputs["a"], dtype=np.float64)]
    n = len(a)
    mids, worst = [], 0.0
    if spec.op == "rmsnorm":
        w = [Fr(float(x)) for x in np.asarray(inputs["b"], dtype=np.float64)]
        A = sum(x * x for x in a) / n + nb.EPS_D
        lo_r, hi_r = nb.sqrt_down(A), nb.sqrt_up(A)
        for x, ww in zip(a, w):
            p = x * ww
            e1, e2 = p / hi_r, p / lo_r
            lo, hi = min(e1, e2), max(e1, e2)
            mid = (lo + hi) / 2
            mids.append(float(mid))
            if mid:
                worst = max(worst, float((hi - lo) / 2 / abs(mid)))
        return np.array(mids, dtype=np.float64), worst
    if spec.op == "softmax":
        import mpmath
        iv = mpmath.iv
        iv.prec = 200

        def fr(t):                                   # exact Fraction of a raw mpf tuple (sign, man, exp, bc)
            sign, man, ex, _ = t
            v = Fr(man) * (Fr(2) ** ex)
            return -v if sign else v
        m = max(a)
        # x - m is a dyadic rational (difference of two binary64 values): numerator / power of two, exact at prec 200
        ex = [iv.exp(iv.mpf((x - m).numerator) / iv.mpf((x - m).denominator)) for x in a]
        tot = ex[0]
        for e in ex[1:]:
            tot = tot + e
        for e in ex:
            q = e / tot
            lo, hi = fr(q._mpi_[0]), fr(q._mpi_[1])
            mid = (lo + hi) / 2
            mids.append(float(mid))
            worst = max(worst, float((hi - lo) / 2 / mid))
        return np.array(mids, dtype=np.float64), worst
    raise ValueError(f"NO_ENCLOSURE_REFERENCE:{spec.op}")


def _hosted_execute(spec, cfg, clang, qemu_path, work, inputs, n_out, call, dt, ct):
    """C-08: the SAME clang kernel object, linked statically with the target sysroot libm, run under qemu-user."""
    from runtime import numeric_characterization as ch
    triple = cfg["triple"]
    cond = ch.target_conditions(triple)
    if cond is None:
        return "ABSTAIN", f"{STATUS_MISSING}:SYSROOT_MISSING:{triple}", {}
    tc = evaluate_toolchain_contract(mode=toolchain_mode())          # C-09: only contracted tools are used
    cap = tc["capabilities"][f"cross_execute_{_EXEC_TRIPLE_ARCH[triple]}"]
    if cap["status"] != "READY":
        return "ABSTAIN", cap["reason"], {"capability": cap}
    gcc = tc["tools"][f"cross_gcc:{triple}"]["resolved_path"]
    qemu_path = tc["tools"][f"qemu:{triple}"]["resolved_path"]
    tb, why = target_bound_or_refusal(spec, triple)
    if tb is None:                                   # C22-NR: exactly one separated reason
        return "ABSTAIN", f"NOT_TESTED:{why}:{spec.op}:{spec.dtype}:{triple}", {"target_conditions": cond}
    a = np.asarray(inputs["a"], dtype=np.float64)
    if spec.op == "softmax" and a.size and not float(a.max() - a.min()) <= 4.0:
        return "ABSTAIN", f"NOT_TESTED:TARGET_BOUND_NOT_DERIVED:DOMAIN:{spec.op}", {}
    if spec.op == "rmsnorm" and a.size and not (float(np.abs(a).max()) <= 2.0 and
                                                 float(np.abs(np.asarray(inputs["b"], dtype=np.float64)).max()) <= 2.0):
        return "ABSTAIN", f"NOT_TESTED:TARGET_BOUND_NOT_DERIVED:DOMAIN:{spec.op}", {}
    work.mkdir(parents=True, exist_ok=True)
    (work / "kern.c").write_text(emit_portable_c_kernel(spec, symbol="k"))
    obj = work / "kern.o"
    subprocess.run([clang, f"--target={triple}", "-ffreestanding", *cfg["cflags"], "-c", str(work / "kern.c"), "-o", str(obj)],
                   check=True, capture_output=True, text=True)
    sig = re.search(r"void k\([^)]*\)", (work / "kern.c").read_text()).group(0)
    main = "#include <stdio.h>\n#include <stddef.h>\n" + sig + ";\n"          # exact prototype (size_t n)
    for nm in ("a", "b", "c"):
        main += _c_array(nm, inputs.get(nm, np.zeros(1, dt)), ct)
    main += f"static {ct} out[{max(n_out, 1)}];\n"
    main += "int main(void){ " + call + " fwrite(out, sizeof(out), 1, stdout); return 0; }\n"
    (work / "main.c").write_text(main)
    exe = work / "run.elf"
    cc = subprocess.run([gcc, "-O0", "-static", str(work / "main.c"), str(obj), "-o", str(exe), "-lm"],
                        capture_output=True, text=True)
    if cc.returncode != 0:
        return "ABSTAIN", "NOT_TESTED:LINK_FAILED:" + (cc.stderr.splitlines() or ["?"])[0][:160], {}
    pre = {}
    if "HARDWARE_SQRT" in tb.get("requires", []):   # C22-NR: precondition of the binary64 rmsnorm derivation
        ok, how = hardware_sqrt_reached(exe, triple, tc["tools"]["llvm-objdump"]["resolved_path"])
        if not ok:
            return "ABSTAIN", f"NOT_TESTED:TARGET_BOUND_NOT_DERIVED:SQRT_NOT_HARDWARE:{how}:{triple}", {}
        pre["sqrt"] = how
    r = subprocess.run([qemu_path, str(exe)], capture_output=True, timeout=300)
    if r.returncode != 0:
        return "QEMU_EXECUTED_MISMATCH", f"QEMU_RC:{r.returncode}", {}
    got = np.frombuffer(r.stdout, dtype=dt)[:n_out]
    if tb.get("reference") == "ENCLOSURE":          # C22-NR: rigorous reference, half-width checked
        from runtime import numeric_bounds as nb
        ref, hw = enclosure_reference(spec, inputs)
        if not hw <= float(nb.REF_ALLOW):
            return "ABSTAIN", f"NOT_TESTED:TARGET_BOUND_NOT_DERIVED:REFERENCE_ENCLOSURE_TOO_WIDE:{hw}", {}
        pre["reference"] = {"kind": "ENCLOSURE", "max_rel_half_width": hw}
        ref = ref[:n_out]
    else:
        ref = np.asarray(reference_execute(spec, inputs), dtype=np.float64).ravel()[:n_out]
    err = float(np.max(np.abs(got.astype(np.float64) - ref))) if n_out else 0.0
    detail = {"max_abs_error": err, "bound": tb["bound"], "bound_basis": tb["basis"], "elements": int(n_out),
              "preconditions": pre,
              "kernel_obj_sha256": hashlib.sha256(obj.read_bytes()).hexdigest(),
              "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "qemu": qemu_path,
              "execution": "QEMU_EMULATED", "link": "hosted static, target sysroot libm", "target_conditions": cond,
              "tool_provenance": cap["provenance"],
              **{k: v for k, v in tb.items() if k not in ("bound", "basis")}}
    if got.size != n_out or not err <= tb["bound"]:
        return "QEMU_EXECUTED_MISMATCH", f"MAX_ABS_ERROR:{err}>{tb['bound']}", detail
    return "QEMU_EXECUTED_MATCH", f"{tb['basis']}:{err}<={tb['bound']}", detail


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
    execution_detail: dict | None = None               # S07-F01: error, bound, executable sha256
    certifying: bool = True                            # C-20: False in RESEARCH mode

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
    markers = vector_arith_markers(target, asm)[:8]       # S07-F02: vector arithmetic by operands, not substrings
    if not markers:
        raise AssertionError(f"CROSS_TARGET_ISA_NOT_EMITTED:{target}:{spec.op}")

    # C-20: only the contracted qemu runs (identity enforced by the mode); an override can only remove it
    qemu_info = tc["tools"].get(f"qemu:{cfg['triple']}") or {}
    qemu_path = qemu_info.get("resolved_path") if qemu_info.get("status") == STATUS_VERIFIED else None
    if qemu_bin_override is not None:
        ov = shutil.which(qemu_bin_override) if qemu_bin_override else None
        qemu_path = qemu_path if ov and qemu_path and os.path.realpath(ov) == os.path.realpath(qemu_path) else None
    exec_detail = None
    if not qemu_path:
        exec_status = "ABSTAIN"
        exec_reason = (f"{STATUS_MISSING}:{cfg['qemu_bin'].upper().replace('-', '_')}_MISSING"
                       if qemu_info.get("status") in (None, STATUS_MISSING) or qemu_bin_override is not None
                       else qemu_info.get("reason", "QEMU_NOT_CONTRACTED"))
    else:                                               # S07-F01: execute, never just 'available'
        exec_status, exec_reason, exec_detail = qemu_execute_and_compare(
            spec, target, cfg, clang_info["resolved_path"], qemu_path, out_dir / "qemu")
        if exec_status == "QEMU_EXECUTED_MISMATCH":
            raise AssertionError(f"CROSS_TARGET_EXECUTION_MISMATCH:{target}:{spec.op}:{exec_reason}")
        if exec_detail is not None:
            exec_detail = dict(exec_detail, qemu_sha256=qemu_info.get("sha256"), qemu_identity=qemu_info.get("identity"))
    if tc["mode"] == "RESEARCH":                        # C-20: research output never carries a proof label
        exec_reason = "RESEARCH_UNCERTIFIED:" + exec_reason.split(":", 1)[-1] if exec_status == "QEMU_EXECUTED_MATCH" \
            else "RESEARCH_UNCERTIFIED:" + exec_reason
        if exec_detail and "bound_basis" in exec_detail:
            exec_detail = {k: v for k, v in exec_detail.items() if k not in ("bound_basis", "theorem")} | \
                {"bound_basis": "RESEARCH_UNCERTIFIED"}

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
        execution_detail=exec_detail,
        certifying=tc["mode"] != "RESEARCH",
    )

@dataclass
class ComposedTransformerBlock:
    dim: int
    dtype: str
    selected_profiles: dict[str, str]
    layer_artifacts: dict[str, AutoDispatchResult]
    composite_contract: Contract
    composite_derivation: dict | None = None            # C-12: stage table of E_{i+1} <= eps_k + delta_r + L E_i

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
            "composite_derivation": self.composite_derivation,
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

    # C-12: composition theorem E_{i+1} <= eps_k + delta_r + L E_i (runtime/numeric_bounds.composite_block_bound).
    # UNVERIFIED when a premise is missing (dtype, characterization of this machine, exp domain).
    composite_contract, derivation = Contract("UNVERIFIED"), None
    research = [op for op, r in layers.items() if r.compiled is None or r.compiled.research]
    if research:                                        # C-20: a research layer is uncertified -> so is the block
        derivation = {"status": "UNVERIFIED", "reason": "RESEARCH_MODE_LAYERS:" + ",".join(research)}
    elif dtype == "float32":
        derivation = composite_block_derivation(dim)
        if derivation.get("status") == "PROVEN":
            composite_contract = Contract("PROVEN_BOUNDED", eps_ulp=derivation["eps"], reference="scalar_reference",
                                          error_kind="abs")

    return ComposedTransformerBlock(
        dim=dim,
        dtype=dtype,
        selected_profiles=profiles,
        layer_artifacts=layers,
        composite_contract=composite_contract,
        composite_derivation=derivation,
    )


def composite_block_derivation(dim: int) -> dict:
    """C-12: the block bound on THIS machine (characterizations keyed by glibc/libm/CPU FMA/numpy + numpy SIMD)."""
    import math
    from fractions import Fraction as Fr

    from runtime import numeric_bounds as nb
    from runtime import numeric_characterization as ch
    g = ch.load("expf_rel_wide_rig")                       # C-16: rigorous enclosures, no A-expl
    m = ch.load("np_expf32_rel_wide_rig")
    if g is None or m is None:
        return {"status": "UNVERIFIED", "reason": "WIDE_EXP_CHARACTERIZATION_MISSING_FOR_THIS_MACHINE"}
    from runtime.numeric_characterization.run_wide import numpy_simd
    if m.get("numpy_simd") != numpy_simd():
        return {"status": "UNVERIFIED", "reason": "NUMPY_SIMD_DISPATCH_DIFFERS_FROM_CHARACTERIZATION"}
    r = nb.composite_block_bound(dim, Fr(float(g["max_rel_error"])), Fr(float(m["max_rel_error"])))
    out = {"status": r["status"], "reason": r.get("reason"),
           "stages": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.get("stages", {}).items()}}
    if r["status"] == "PROVEN":
        out.update(eps=math.nextafter(float(r["bound"]), math.inf), domain=r["domain"], theorem=r["theorem"],
                   assumptions=r["assumptions"], rho_expf=g["max_rel_error"], rho_np_expf32=m["max_rel_error"])
    return out
