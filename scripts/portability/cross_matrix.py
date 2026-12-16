"""C-22: cross-platform matrix with separated evidence classes.

    python3 scripts/portability/cross_matrix.py OUT.json

Each cell (arch, profile/target, op, dtype, size) records exactly ONE execution class:
  NATIVE_EXECUTED   ran on this x86-64 host, compared with the float64/exact reference within the cell's bound
  QEMU_EMULATED     target object ran under the contracted qemu-user
  STATIC_ISA_ONLY   target object built and its vector instructions found; NOT EXECUTED - its status is
                    NOT_EXECUTED, never PASS (C22-NR), and its reason says why (one of the separated reasons)
  NOT_TESTED        with a reason (host cannot execute the profile, tool missing, ...)
plus `proof`: whether a derivation (bound) exists for the cell. Mismatches are recorded as FAIL, never hidden.
"""
from __future__ import annotations

import json
import platform
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from runtime import cross_platform as cp  # noqa: E402
from runtime.hw.contracts import Contract  # noqa: E402
from runtime.universal_kernel import ComputeKernelSpec, derive_abs_bound, reference_execute  # noqa: E402

OPS = ("elementwise_add", "fma", "dot_product", "rmsnorm", "softmax")
DTYPES = ("float32", "float64")
SIZES = (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 130, 1031)
PROFILES = ("scalar_c", "avx2_generic", "avx512_generic")
TARGETS = ("aarch64_neon", "riscv64_rvv")
ELF_MACHINE = {"aarch64_neon": 183, "riscv64_rvv": 243}


def spec(op, dtype, n):
    eps = 1e-5 if dtype == "float32" else 1e-12
    c = Contract("EMPIRICALLY_BOUNDED", eps_ulp=eps * max(1, n), reference="scalar_reference", error_kind="abs")
    return ComputeKernelSpec(name=f"c22_{op}_{dtype}_{n}", op=op, dtype=dtype, shape=(n,), contract=c)


def elf_header(path: str) -> dict:
    h = Path(path).read_bytes()[:20]
    return {"class": h[4], "little_endian": h[5] == 1, "e_machine": struct.unpack("<H", h[18:20])[0]}


def native_cell(op, dtype, n, profile, work: Path) -> dict:
    from runtime.hw.dispatch import BackendRefused
    from runtime.universal_dispatch import host_can_execute, select_and_build_universal_kernel
    from runtime.hw.discovery import discover
    sp = spec(op, dtype, n)
    cell = {"arch": platform.machine(), "where": profile, "op": op, "dtype": dtype, "n": n,
            "proof": derive_abs_bound(sp, profile) is not None}
    ok, why = host_can_execute(profile, discover())
    if not ok:
        return cell | {"class": "NOT_TESTED", "reason": f"HOST_CANNOT_EXECUTE:{why}"}
    try:
        res = select_and_build_universal_kernel(sp, work, forced=profile)
    except BackendRefused as e:
        return cell | {"class": "NOT_TESTED", "reason": f"REFUSED:{str(e)[:160]}"}
    _, _, inputs, _, _ = cp._inputs_and_call(sp)
    k = res.compiled
    got = np.asarray(k.run(inputs), dtype=np.float64).ravel()
    ref = np.asarray(reference_execute(sp, inputs), dtype=np.float64).ravel()
    err = float(np.max(np.abs(got - ref))) if got.size else 0.0
    bound = k.certified_contract.eps_ulp
    return cell | {"class": "NATIVE_EXECUTED", "status": "PASS" if got.size == ref.size and err <= bound else "FAIL",
                   "max_abs_error": err, "bound": bound, "certified": k.certified_contract.mode,
                   "elf": elf_header(str(k.so_path))}


def cross_cell(op, dtype, n, target, work: Path) -> dict:
    sp = spec(op, dtype, n)
    cell = {"arch": target.split("_")[0], "where": target, "op": op, "dtype": dtype, "n": n,
            "proof": derive_abs_bound(sp) is not None}
    try:
        rep = cp.cross_compile_and_verify_isa(sp, work, target=target)
    except AssertionError as e:
        status = "FAIL" if "EXECUTION_MISMATCH" in str(e) else "NOT_TESTED"
        return cell | {"class": "NOT_TESTED" if status == "NOT_TESTED" else "QEMU_EMULATED", "status": status,
                       "reason": str(e)[:200]}
    elf = elf_header(rep.obj_path)
    if rep.execution_status == "QEMU_EXECUTED_MATCH":
        cls, status = "QEMU_EMULATED", "PASS"
    elif rep.execution_status == "ABSTAIN":
        cls, status = "STATIC_ISA_ONLY", "NOT_EXECUTED"          # C22-NR: never counted as a success
    else:
        cls, status = "QEMU_EMULATED", "FAIL"
    d = rep.execution_detail or {}
    return cell | {"class": cls, "status": status, "execution_status": rep.execution_status,
                   "reason": rep.execution_reason[:200], "elf": elf,
                   "abi_ok": elf["class"] == 2 and elf["little_endian"] and elf["e_machine"] == ELF_MACHINE[target],
                   "isa_markers": rep.isa_markers_found[:3],
                   **({"bound_basis": d.get("bound_basis"), "max_abs_error": d.get("max_abs_error"), "bound": d.get("bound"),
                       "preconditions": d.get("preconditions")} if cls == "QEMU_EMULATED" else {})}


def run_targets(out: Path, sizes=SIZES, ops=OPS, dtypes=DTYPES, targets=TARGETS) -> dict:
    """C22-NR: the 280 target cells only; success = QEMU_EXECUTED_MATCH, counted by bound basis."""
    from collections import Counter
    t0 = time.time()
    cells = []
    with tempfile.TemporaryDirectory() as td:
        for op in ops:
            for dt in dtypes:
                for n in sizes:
                    for t in targets:
                        cells.append(cross_cell(op, dt, n, t, Path(td) / f"x-{op}-{dt}-{n}-{t}"))
    match = [c for c in cells if c.get("execution_status") == "QEMU_EXECUTED_MATCH"]
    rep = {"host": platform.machine(), "seconds": round(time.time() - t0, 1), "cells": cells,
           "summary": {"cells": len(cells), "QEMU_EXECUTED_MATCH": len(match),
                       "by_basis": dict(Counter(c["bound_basis"] for c in match)),
                       "not_executed": dict(Counter(":".join(c["reason"].split(":")[:2]) for c in cells
                                                    if c["status"] == "NOT_EXECUTED")),
                       "fail": sum(1 for c in cells if c.get("status") == "FAIL"),
                       "by_class_status": dict(Counter(f"{c['class']}:{c['status']}" for c in cells))}}
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


def native_profiles() -> tuple[str, ...]:
    """C-28: the universal profiles that can run natively on this host's architecture."""
    return {"x86_64": PROFILES, "aarch64": ("scalar_c", "neon_generic")}.get(platform.machine(), ("scalar_c",))


def run_native(out: Path, sizes=SIZES, ops=OPS, dtypes=DTYPES) -> dict:
    """C-28: host-native cells only (the arm64 CI runner uses this)."""
    t0 = time.time()
    cells = []
    with tempfile.TemporaryDirectory() as td:
        for op in ops:
            for dt in dtypes:
                for n in sizes:
                    for p in native_profiles():
                        cells.append(native_cell(op, dt, n, p, Path(td) / f"n-{op}-{dt}-{n}-{p}"))
    from collections import Counter
    rep = {"host": platform.machine(), "seconds": round(time.time() - t0, 1), "cells": cells,
           "summary": dict(Counter(f"{c['where']}:{c['class']}:{c.get('status', '-')}" for c in cells))}
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


def run(out: Path, sizes=SIZES, ops=OPS, dtypes=DTYPES, profiles=PROFILES, targets=TARGETS) -> dict:
    t0 = time.time()
    cells = []
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        for op in ops:
            for dt in dtypes:
                for n in sizes:
                    for p in profiles:
                        cells.append(native_cell(op, dt, n, p, w / f"n-{op}-{dt}-{n}-{p}"))
                    for t in targets:
                        cells.append(cross_cell(op, dt, n, t, w / f"x-{op}-{dt}-{n}-{t}"))
    from collections import Counter
    rep = {"host": platform.machine(), "seconds": round(time.time() - t0, 1), "cells": cells,
           "summary": {f"{c['where']}:{c['class']}:{c.get('status', '-')}": v
                       for c, v in [(json.loads(k), v) for k, v in Counter(
                           json.dumps({"where": c["where"], "class": c["class"], "status": c.get("status")}, sort_keys=True)
                           for c in cells).items()]}}
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "targets":
        r = run_targets(Path(sys.argv[1]))
        print(json.dumps(r["summary"], indent=1), r["seconds"])
        sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[2] == "native":
        r = run_native(Path(sys.argv[1]))
        print(json.dumps(r["summary"], indent=1), r["seconds"])
        sys.exit(0)
    r = run(Path(sys.argv[1]))
    print(json.dumps(r["summary"], indent=1), r["seconds"])
