"""C-18: build every frontend/*_avx512 generator with LLVM/MLIR 22 (static only), disassemble the machine code and
compare it with the 30 IR-derived contracts of C-07. IR properties and machine-code properties are reported apart:
a generator whose IR has no vector ops may still be vectorized by LLVM (or not).

Nothing is executed: the builders' Tiger Lake CPU gate (require_cpu) is replaced by a no-op INSIDE this script's
process only, because building is not running. Tools are taken from LLVM22_BIN (a private directory of *-22 names);
their sha256 and package versions are recorded.

    LLVM22_BIN=/opt/llvm22-shim python3 scripts/portability/llvm22_frontend_check.py OUT_DIR"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))
TOOLS = ("clang-22", "llc-22", "opt-22", "mlir-opt-22", "mlir-translate-22", "llvm-objdump-22")
_ARITH = re.compile(r"^v(add|sub|mul|div|fmadd|fmsub|fnmadd|fnmsub|max|min|sqrt|rsqrt|rcp|pmaddwd|pmaddubsw|pdpbusd|pdpwssd|"
                    r"padd|psub|pmul|pand|por|pxor|pternlog|dpbf16|cvt|exp|scalef|getexp|round|reduce|range|perm2|"
                    r"pmax|pmin|pabs|psll|psrl|psra|andp|orp|xorp|blendv|cmp|pcmp)")


def provenance(bin_dir: Path) -> dict:
    out = {}
    for t in TOOLS:
        p = bin_dir / t
        real = Path(os.path.realpath(p))
        ver = subprocess.run([str(p), "--version"], capture_output=True, text=True).stdout.splitlines()
        out[t] = {"path": str(p), "real": str(real), "sha256": hashlib.sha256(real.read_bytes()).hexdigest(),
                  "version": next((l.strip() for l in ver if "version" in l.lower()), None)}
    pk = subprocess.run(["dpkg-query", "-W", "-f=${Package} ${Version}\n", "clang-22", "llvm-22", "mlir-22-tools",
                         "libmlir-22", "libllvm22"], capture_output=True, text=True).stdout.strip().splitlines()
    return {"tools": out, "packages": pk, "source": "apt.llvm.org llvm-toolchain-noble-22"}


def classify(asm: str) -> dict:
    c = Counter()
    for line in asm.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        ins = " ".join(p.strip() for p in parts[1:]).strip()
        mnem = ins.split(" ")[0]
        if mnem.startswith(("vmov", "vperm", "vshuf", "vunpck", "vinsert", "vextract", "vpunpck", "vpshuf", "vbroadcast", "vpbroadcast")) \
                and ("%zmm" in ins or "%ymm" in ins):
            c["vector_moves_ymm_zmm"] += 1
            continue
        if not mnem.startswith("v") or not _ARITH.match(mnem):
            continue
        if "%zmm" in ins:
            c["arith_zmm"] += 1
        elif "%ymm" in ins:
            c["arith_ymm"] += 1
        elif re.search(r"(ss|sd|sh)$", mnem) or mnem.startswith(("vcvtss", "vcvtsd", "vcvtsi")):
            c["scalar_vex"] += 1
        else:
            c["arith_xmm_packed"] += 1
    return dict(c)


def machine_vector(c: dict) -> str:
    if c.get("arith_zmm"):
        return "ZMM_VECTOR_ARITH"
    if c.get("arith_ymm"):
        return "YMM_VECTOR_ARITH"
    if c.get("arith_xmm_packed"):
        return "XMM_PACKED_ARITH"
    if c.get("vector_moves_ymm_zmm"):
        return "VECTOR_DATA_MOVEMENT_ONLY"
    return "SCALAR_ONLY"


def ir_has_vector_arith(ir: str) -> bool:
    return bool(re.search(r"\b(arith|math)\.(?!constant\b)[a-z_]+ [^\n]*: vector<", ir) or "vector.fma" in ir or "vector.reduction" in ir
                or "vector.contract" in ir)


def verdict(contract_path: str, machine: dict, ir_vector: bool) -> str:
    """Machine-code verdict; IR facts only decide whether 'data movement only' is acceptable."""
    mv = machine_vector(machine)
    if contract_path == "MANDATORY":
        ok = mv in ("ZMM_VECTOR_ARITH", "YMM_VECTOR_ARITH") or (not ir_vector and mv == "VECTOR_DATA_MOVEMENT_ONLY")
        return "CONSISTENT" if ok else "CONTRADICTED"
    if contract_path == "COMPILER_DEPENDENT":
        vec = machine.get("arith_zmm", 0) + machine.get("arith_ymm", 0) + machine.get("arith_xmm_packed", 0)
        return f"VECTORIZED_BY_LLVM:{mv}({vec} of {vec + machine.get('scalar_vex', 0)} arith)" if vec else "NOT_VECTORIZED"
    return "OBSERVED:" + mv


def main(out_dir: Path) -> dict:
    bin_dir = Path(os.environ.get("LLVM22_BIN", "/opt/llvm22-shim"))
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
    import frontend_contracts as fc
    contracts = {c["match"]: c for c in json.loads((fc.OUT).read_text())["contracts"]}
    rows = {}
    for mod, builder, emitter, kw, so_name in fc.TABLE:
        m = importlib.import_module(f"frontend.{mod}")
        if hasattr(m, "require_cpu"):
            m.require_cpu = lambda: None                       # static build only (see module doc)
        fn = getattr(m, builder)
        sig = inspect.signature(fn)
        args = {k: v for k, v in kw.items() if k in sig.parameters}
        if builder.endswith("hadamard_mxfp4_avx512"):
            args["mode"] = "fwht" if "fwht" in emitter else "mxfp4_gemm"
        work = Path(tempfile.mkdtemp(prefix=f"llvm22-{so_name}-", dir=out_dir))
        row = {"generator": f"{mod}:{emitter}", "params": kw, "contract_vector_path": contracts[so_name]["vector_path"],
               "ir_vector_shapes": contracts[so_name]["vector_shapes"]}
        try:
            res = fn(work, **args)
            so = Path(res[1] if isinstance(res, tuple) else res)
            row["so"] = so.name
            row["so_sha256"] = hashlib.sha256(so.read_bytes()).hexdigest()
            asm = subprocess.run([str(bin_dir / "llvm-objdump-22"), "-d", "--no-show-raw-insn", str(so)],
                                 capture_output=True, text=True).stdout
            row["symbol_present"] = contracts[so_name]["symbol"] in asm
            row["machine"] = classify(asm)
            row["machine_vector"] = machine_vector(row["machine"])
            ir = getattr(m, emitter)(**kw)
            row["ir_vector_arith"] = ir_has_vector_arith(ir)
            row["verdict"] = verdict(row["contract_vector_path"], row["machine"], row["ir_vector_arith"])
            row["build"] = "OK"
        except Exception as e:        # noqa: BLE001
            row["build"] = f"FAILED:{type(e).__name__}:{str(e)[:300]}"
            row["verdict"] = "NOT_TESTED:BUILD_FAILED"
        rows[so_name] = row
    rep = {"provenance": provenance(bin_dir), "execution": "NONE (static build + disassembly)", "rows": rows,
           "summary": dict(Counter(r["verdict"] for r in rows.values()))}
    (out_dir / "llvm22-frontend-check.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    r = main(d)
    print(json.dumps(r["summary"]))
    for k, v in r["rows"].items():
        print(k, v["contract_vector_path"], v.get("machine_vector"), v["verdict"], v["build"][:80])
