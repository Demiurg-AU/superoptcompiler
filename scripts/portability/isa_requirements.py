"""C-26: actual ISA requirements of the 30 generators, derived from LLVM 22's own instruction tables.

For every generator (scripts/portability/witness/frontend_contracts.TABLE) the kernel is BUILT with LLVM/MLIR 22 (never
run here; the Tiger Lake build gate is a no-op inside this process only, as in C-18) and the record holds:
source MLIR, lowered MLIR and optimized LLVM IR (sha256 + vector intrinsics/types), machine code (sha256 + mnemonic
histogram), and the ACTUALLY REQUIRED ISA features.

Required features: every machine instruction of the shared object is decoded by llvm-mc-22 (--disassemble
-show-inst) to its MCInst opcode; the opcode's isel predicate list comes from LLVM 22's X86 TableGen records
(llvm-tblgen -print-records at tag llvmorg-22.1.8, extracted once into PREDICATES). Positive Has* predicates are
mapped to /proc/cpuinfo flags; mode predicates and negative (No*) predicates are not requirements. A predicate the
map does not know is reported as UNMAPPED, never dropped. (llvm-mc's assembler accepts every encoding regardless of
-mattr, so 'remove a feature and re-assemble' cannot work; see the C-26 gate.)

    PATH=/opt/llvm22-shim:$PATH python3 scripts/portability/isa_requirements.py PREDICATES.tsv OUT.json"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "portability" / "witness"))

PRED_TO_FLAG = {
    "HasCMOV": "cmov", "HasMMX": "mmx", "HasSSE1": "sse", "HasSSE2": "sse2", "HasSSE3": "pni", "HasSSSE3": "ssse3",
    "HasSSE41": "sse4_1", "HasSSE42": "sse4_2", "HasPOPCNT": "popcnt", "HasAVX": "avx", "HasAVX2": "avx2",
    "HasFMA": "fma", "HasF16C": "f16c", "HasBMI": "bmi1", "HasBMI2": "bmi2", "HasLZCNT": "abm", "HasMOVBE": "movbe",
    "HasAES": "aes", "HasPCLMUL": "pclmulqdq", "HasAVX512": "avx512f", "HasCDI": "avx512cd", "HasDQI": "avx512dq",
    "HasBWI": "avx512bw", "HasVLX": "avx512vl", "HasVBMI": "avx512vbmi", "HasVBMI2": "avx512_vbmi2",
    "HasIFMA": "avx512ifma", "HasVNNI": "avx512_vnni", "HasBITALG": "avx512_bitalg", "HasVPOPCNTDQ": "avx512_vpopcntdq",
    "HasBF16": "avx512_bf16", "HasFP16": "avx512_fp16", "HasVP2INTERSECT": "avx512_vp2intersect", "HasGFNI": "gfni",
    "HasVAES": "vaes", "HasVPCLMULQDQ": "vpclmulqdq", "HasAVXVNNI": "avx_vnni", "HasADX": "adx", "HasSHA": "sha_ni",
    "HasRDRAND": "rdrand", "HasRDSEED": "rdseed", "HasFSGSBase": "fsgsbase", "HasMOVDIRI": "movdiri",
    "HasCLFLUSHOPT": "clflushopt", "HasCLWB": "clwb", "HasXSAVE": "xsave", "HasPREFETCHI": "prefetchi",
    "HasPrefetchW": "3dnowprefetch", "HasERMSB": "erms", "HasFSRM": "fsrm", "HasCX16": "cx16", "HasCX8": "cx8",
    "HasX87": "fpu", "HasNOPL": "nopl", "HasLAHFSAHF64": "lahf_lm", "HasCRC32": "sse4_2", "HasSSEPrefetch": "sse",
}
# codegen-policy / ABI predicates of LLVM 22 that select between encodings but name no CPU feature
POLICY_ONLY = {"ImportCallOptimizationDisabled", "PreferLegacySetCC"}
NOT_A_REQUIREMENT = re.compile(r"^(No|Not|In\d|In64BitMode|Is64Bit|IsLP64|UseSSE|UseAVX|OptFor|FastMem|"
                               r"HasFastMem|HasFastLZCNT|HasFastSHLDRotate|UseIncDec|HasNDD|HasEGPR|HasZU|"
                               r"TruePredicate|HasAVX10_|PreferNoGather|NoEGPR|HasAVX1Only|UseIndirectThunk|"
                               r"IsNotPIC|IsPS4|IsNaCl|HasMFence|HasSERIALIZE)")

ISA_PATTERNS = {  # C-18 families, kept for comparison with its isa-feature-usage.json
    "AVX512_VNNI": r"^vpdp(bus|ws)d", "AVX512_BF16": r"^v(dpbf16ps|cvtne2?ps2bf16)", "AVX512BW_PMADDWD": r"^vpmaddwd",
    "FMA": r"^vf(n)?m(add|sub)", "AVX512_FP16": r"^v\w+ph$|^vcvtph2|^vcvtps2ph"}


def load_predicates(tsv: Path) -> dict[str, list[str]]:
    out = {}
    for line in tsv.read_text().splitlines():
        name, rhs = line.split("\t", 1)
        out[name] = re.findall(r"[A-Za-z0-9_]+", rhs.split("=", 1)[1])
    return out


def requirement(preds: list[str]) -> tuple[set[str], set[str]]:
    flags, unmapped = set(), set()
    for p in preds:
        if NOT_A_REQUIREMENT.match(p) or p in POLICY_ONLY:
            continue
        if p in PRED_TO_FLAG:
            flags.add(PRED_TO_FLAG[p])
        else:
            unmapped.add(p)
    return flags, unmapped


def decode(so: Path, bin_dir: Path) -> list[tuple[str, str]]:
    """(mnemonic text, MCInst opcode) for every instruction in executable sections."""
    dump = subprocess.run([str(bin_dir / "llvm-objdump-22"), "-d", str(so)], capture_output=True, text=True,
                          check=True).stdout
    lines = []
    for l in dump.splitlines():
        m = re.match(r"^\s+[0-9a-f]+:\s(.*)$", l)
        if not m:
            continue
        parts = m.group(1).split("\t")
        bs = parts[0].split()
        if not bs or not all(re.fullmatch(r"[0-9a-f]{2}", b) for b in bs):
            continue
        mn = parts[1].strip() if len(parts) > 1 and parts[1].strip() else ""
        if mn:
            lines.append((bs, mn))
        elif lines:                                   # objdump continuation line: more bytes of the same instruction
            lines[-1][0].extend(bs)
    # one llvm-mc call per DISTINCT encoding (a single stream re-synchronises differently on some byte runs, so
    # instruction boundaries are taken from objdump and each encoding is decoded alone)
    cache: dict[str, str] = {}
    ops = []
    for bs, _ in lines:
        key = " ".join(bs)
        if key not in cache:
            mc = subprocess.run([str(bin_dir / "llvm-mc-22"), "--disassemble", "-show-inst", "-triple=x86_64"],
                                input=" ".join("0x" + b for b in bs) + "\n", capture_output=True, text=True).stdout
            got = re.findall(r"<MCInst #\d+ (\w+)", mc)
            if len(got) != 1:
                raise RuntimeError(f"DECODE_NOT_ONE:{key}:{got}")
            cache[key] = got[0]
        ops.append(cache[key])
    return [(mn, op) for (_, mn), op in zip(lines, ops)]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _ir_facts(text: str) -> dict:
    return {"vector_types": sorted(set(re.findall(r"<\d+ x (?:float|double|half|bfloat|i\d+)>", text)))[:12],
            "intrinsics": sorted(set(re.findall(r"@llvm\.([a-z0-9_.]+)", text)))[:40],
            "fma_intrinsic": bool(re.search(r"@llvm\.fma\.|@llvm\.fmuladd\.", text)),
            "fast_math_contract": bool(re.search(r"\b(contract|fast)\b\s+(?:float|double|<)", text))}


def generator_record(entry, preds: dict, bin_dir: Path, host_flags: set[str]) -> dict:
    mod, builder, emitter, kw, so_name = entry
    m = importlib.import_module(f"frontend.{mod}")
    if hasattr(m, "require_cpu"):
        m.require_cpu = lambda: None              # building is not running (same rule as C-18)
    fn = getattr(m, builder)
    args = {k: v for k, v in kw.items() if k in inspect.signature(fn).parameters}
    if builder.endswith("hadamard_mxfp4_avx512"):
        args["mode"] = "fwht" if "fwht" in emitter else "mxfp4_gemm"
    work = Path(tempfile.mkdtemp(prefix=f"c26-{so_name}-"))
    res = fn(work, **args)
    so = Path(res[1] if isinstance(res, tuple) else res)
    rec = {"generator": f"{mod}:{emitter}", "builder": builder, "params": kw, "so": so.name,
           "declared_hardware": "runtime.cpu_contract: Tiger Lake model 141 + REQUIRED_FLAGS (unchanged)"}
    stem = so.stem
    for label, name in (("source_mlir", f"{stem}.mlir"), ("lowered_mlir", f"{stem}.lowered.mlir"),
                        ("llvm_ir", f"{stem}.ll"), ("optimized_ir", "optimized.ll")):
        p = work / name
        how = "builder output"
        if label == "optimized_ir" and not p.exists() and (work / f"{stem}.ll").exists():
            # these builders hand their LLVM IR straight to llc-22 -O3 (no IR optimization pipeline): the IR that
            # reaches code generation IS the builder's .ll
            p = work / f"{stem}.ll"
            how = "no separate optimized IR: the builder's .ll goes directly to llc-22 -O3 -mcpu=tigerlake"
        rec[label] = {"sha256": _sha(p), "how": how} if p.exists() else {"sha256": None, "note": "not produced"}
        if p.exists() and label == "optimized_ir":
            rec[label] |= _ir_facts(p.read_text())
    rec["machine_code"] = {"so_sha256": _sha(so)}
    insts = decode(so, bin_dir)
    rec["machine_code"]["instructions"] = len(insts)
    rec["machine_code"]["mnemonics"] = dict(Counter(mn for mn, _ in insts).most_common())
    req, unm, why = set(), set(), {}
    norec = sorted({op for _, op in insts if op not in preds})
    rec["opcodes_without_tablegen_record"] = norec     # must be empty: every X86 instruction has a Predicates field
    for mn, op in insts:
        if op not in preds:
            continue
        f, u = requirement(preds[op])
        for x in f - req:
            why[x] = f"{mn} ({op})"
        req |= f
        unm |= u
    rec["required_features"] = sorted(req)
    rec["first_instruction_requiring"] = dict(sorted(why.items()))
    rec["unmapped_predicates"] = sorted(unm)
    rec["isa_families_c18"] = {k: sum(1 for mn, _ in insts if re.match(p, mn)) for k, p in ISA_PATTERNS.items()}
    rec["host_has_required"] = sorted(req - host_flags) == []
    rec["host_missing"] = sorted(req - host_flags)
    return rec


def requirements_of_object(obj: Path, preds: dict, bin_dir: Path) -> set[str]:
    req = set()
    for _, op in decode(obj, bin_dir):
        req |= requirement(preds.get(op, []))[0]
    return req


def host_flags() -> set[str]:
    return set(re.search(r"^flags\s*:\s*(.*)$", Path("/proc/cpuinfo").read_text(), re.M).group(1).split())


def gate(required: set[str] | list[str], host: set[str]) -> dict:
    """NATIVE_EXECUTION_NON_TIGERLAKE harness gate: a kernel may run only when the host has ALL derived features."""
    miss = sorted(set(required) - set(host))
    return {"allowed": not miss, "missing": miss,
            "evidence_class": "NATIVE_EXECUTION_NON_TIGERLAKE" if not miss else "NOT_TESTED:HOST_LACKS_FEATURES"}


def run_if_supported(required, host, runner):
    g = gate(required, host)
    return g | ({"result": runner()} if g["allowed"] else {"result": None})


def main(pred_tsv: Path, out: Path) -> dict:
    import os
    import frontend_contracts as fc
    bin_dir = Path(os.environ.get("LLVM22_BIN", "/opt/llvm22-shim"))
    preds = load_predicates(pred_tsv)
    host = set(re.search(r"^flags\s*:\s*(.*)$", Path("/proc/cpuinfo").read_text(), re.M).group(1).split())
    rows = {}
    for e in fc.TABLE:
        try:
            rows[e[4]] = generator_record(e, preds, bin_dir, host)
        except Exception as x:          # noqa: BLE001
            rows[e[4]] = {"generator": f"{e[0]}:{e[2]}", "error": f"{type(x).__name__}:{str(x)[:300]}"}
    rep = {"method": __doc__.split("\n\n")[1], "predicates_sha256": _sha(pred_tsv), "predicate_records": len(preds),
           "llvm_mc_sha256": _sha(Path(os.path.realpath(bin_dir / "llvm-mc-22"))), "rows": rows,
           "union_required": sorted(set().union(*(set(r.get("required_features", [])) for r in rows.values())))}
    out.write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    r = main(Path(sys.argv[1]), Path(sys.argv[2]))
    for k, v in r["rows"].items():
        print(k, v.get("required_features", v.get("error")), v.get("unmapped_predicates", ""))


def inner_loop_costs(optimized_ll: Path, bin_dir: Path, mcpu: str = "tigerlake") -> list[dict]:
    """ESTIMATE only: llc-22 -O3 -mcpu=MCPU on the builder's optimized IR, every innermost loop body (label with
    'Inner Loop Header' up to the backward branch) analysed by llvm-mca-22; Block RThroughput in cycles/iteration."""
    asm = subprocess.run([str(bin_dir / "llc-22"), "-O3", f"-mcpu={mcpu}", str(optimized_ll), "-o", "-"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    out = []
    for i, l in enumerate(asm):
        m = re.match(r"^(\.LBB\w+):", l)
        if not m:
            continue
        hdr = [x for x in asm[i:i + 6] if x.strip().startswith("#") or x is l]
        if not any("Inner Loop Header" in x for x in hdr):
            continue
        body = []
        for l2 in asm[i + 1:]:
            s = l2.split("#")[0].rstrip()
            if not s.strip() or s.strip().startswith("."):
                if re.match(r"^\.LBB", l2):
                    body.append(None)        # fall-through block inside the loop
                continue
            body.append(s.strip())
            if re.match(rf"^j\w+\s+{re.escape(m.group(1))}$", s.strip()):
                break
        body = [b for b in body if b]
        mca = subprocess.run([str(bin_dir / "llvm-mca-22"), f"-mcpu={mcpu}", "-iterations=100"],
                             input="\n".join(body) + "\n", capture_output=True, text=True).stdout
        rt = re.search(r"Block RThroughput:\s*([\d.]+)", mca)
        out.append({"loop": m.group(1), "instructions": len(body),
                    "mnemonics": dict(Counter(b.split()[0] for b in body)),
                    "block_rthroughput_cycles": float(rt.group(1)) if rt else None})
    return out
