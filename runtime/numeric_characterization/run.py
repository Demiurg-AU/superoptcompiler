"""C-03: compute and store characterizations for THIS machine.

  python -m runtime.numeric_characterization.run expf            # rho of expf on [-4, 0] (C, exhaustive)
  python -m runtime.numeric_characterization.run silu PROFILE    # exhaustive S_k vs S_r on [-2, 2]
  python -m runtime.numeric_characterization.run swiglu PROFILE  # same, through the swiglu kernel with b = 1
Every run writes data/<kind>[-<profile>]-<conditions key>.json with the conditions and the tool hashes."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from runtime.hw.contracts import Contract
from runtime.numeric_characterization import DATA, conditions_key, machine_conditions
from runtime.universal_kernel import ComputeKernelSpec, compile_and_certify_kernel, reference_execute

HERE = Path(__file__).resolve().parent
U32 = 2.0 ** -24
CHUNK = int(__import__("os").environ.get("CHAR_CHUNK", 1 << 24))


def _ranges(lo_bits_pos_max: int):
    """binary32 bit patterns of [-v, v] where v has bit pattern lo_bits_pos_max: +0..+v and -0..-v."""
    return [(0, lo_bits_pos_max), (0x80000000, 0x80000000 + lo_bits_pos_max)]


def exhaustive_unary(op: str, profile: str, bb: float = 2.0) -> dict:
    n = 1 << 12
    spec = ComputeKernelSpec(name=f"char_{op}", op=op, dtype="float32", shape=(n,),
                             contract=Contract("EMPIRICALLY_BOUNDED", eps_ulp=1.0, reference="scalar_reference", error_kind="abs"))
    td = Path(tempfile.mkdtemp(prefix="superopt-char-"))
    k = compile_and_certify_kernel(spec, td, profile=profile)
    t0 = time.time()
    worst_d = 0.0
    worst_sw = 0.0
    neq = 0
    total = 0
    max_abs_s = 0.0
    for lo, hi in _ranges(0x40000000):                          # 2.0 = 0x40000000
        for start in range(lo, hi + 1, CHUNK):
            stop = min(start + CHUNK, hi + 1)
            x = np.arange(start, stop, dtype=np.uint64).astype(np.uint32).view(np.float32)
            sp = ComputeKernelSpec(name=spec.name, op=op, dtype="float32", shape=(x.size,), contract=spec.contract)
            inp = {"a": x, "b": np.ones_like(x)} if op == "fused_swiglu" else {"a": x}
            got = _run(k, sp, inp)
            ref = reference_execute(sp, inp)
            g64, r64 = got.astype(np.float64), ref.astype(np.float64)
            d = np.abs(g64 - r64)
            nz = d != 0
            neq += int(nz.sum())
            total += x.size
            worst_d = max(worst_d, float(d.max()))
            if nz.any():
                worst_sw = max(worst_sw, float((d * bb + U32 * bb * (np.abs(g64) + np.abs(r64)))[nz].max()))
            max_abs_s = max(max_abs_s, float(np.abs(g64).max()))
    return {"kind": op, "profile": profile, "domain": "every binary32 in [-2, 2] (+-0 .. +-2)", "inputs": total,
            "kernel_so_sha256": k.so_sha256, "max_abs_diff_kernel_vs_reference": worst_d, "inputs_differing": neq,
            "swiglu_bound_term_b_max": bb, "max_swiglu_term": worst_sw, "max_abs_S": max_abs_s,
            "seconds": round(time.time() - t0, 1)}


def _run(k, spec, inp):
    """Run a compiled universal kernel on an arbitrary-length input (the kernel takes n as an argument)."""
    import ctypes
    lib = ctypes.CDLL(str(k.so_path))
    fn = getattr(lib, k.symbol)
    a = np.ascontiguousarray(inp["a"], dtype=np.float32)
    out = np.empty_like(a)
    P = ctypes.POINTER(ctypes.c_float)
    if "b" in inp:
        b = np.ascontiguousarray(inp["b"], dtype=np.float32)
        fn(a.ctypes.data_as(P), b.ctypes.data_as(P), out.ctypes.data_as(P), ctypes.c_size_t(a.size))
    else:
        fn(a.ctypes.data_as(P), out.ctypes.data_as(P), ctypes.c_size_t(a.size))
    return out


def expf_rho() -> dict:
    exe = Path(tempfile.mkdtemp()) / "expf_rel"
    subprocess.run(["cc", "-O2", str(HERE / "expf_rel.c"), "-o", str(exe), "-lm"], check=True)
    t0 = time.time()
    out = json.loads(subprocess.run([str(exe), "-4", "0"], capture_output=True, text=True, check=True).stdout)
    out.update({"kind": "expf_rel", "domain": "every binary32 t in [-4, 0]", "reference": "expl (x87 80-bit); assumption A-expl: rel error <= 2^-40",
                "tool_sha256": hashlib.sha256((HERE / "expf_rel.c").read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 1)})
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    res = expf_rho() if what == "expf" else exhaustive_unary({"silu": "silu", "swiglu": "fused_swiglu"}[what], sys.argv[2])
    res["conditions"] = machine_conditions()
    res["tool_run_py_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{res['kind']}-{conditions_key()}.json" if what == "expf" else f"{res['kind']}-{res['profile']}-{conditions_key()}.json"
    (DATA / name).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(name, json.dumps({k: v for k, v in res.items() if k != "conditions"})[:400])
