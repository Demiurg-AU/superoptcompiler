"""PORT-X3: infer the ISA requirements of a built artifact, using the assembler as oracle.

For every distinct SIMD/extension instruction that `objdump` finds, GNU as is asked
whether it still assembles when one extension X is knocked out of the full set
(`-march=generic64+<all>+noX`). Rejected -> the instruction requires X. Batched: one
assembler run per X for all instructions (error lines -> rejected).

Fail-closed: an instruction no single X accepts, or one that does not assemble under
exactly its attributed extensions (sufficiency witness), is UNKNOWN and the inventory is marked
incomplete; callers must then keep the artifact's previous restriction (PORT-R13).
Output uses Linux /proc/cpuinfo flag names, like runtime.hw.discovery.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

# gas extension name -> linux flag name
GAS2LINUX = {
    "sse3": "pni", "ssse3": "ssse3", "sse4.1": "sse4_1", "sse4.2": "sse4_2", "popcnt": "popcnt",
    "lzcnt": "abm", "bmi": "bmi1", "bmi2": "bmi2", "movbe": "movbe", "adx": "adx", "aes": "aes",
    "pclmul": "pclmulqdq", "sha": "sha_ni", "gfni": "gfni", "rdrnd": "rdrand", "rdseed": "rdseed",
    "rdpid": "rdpid", "movdiri": "movdiri", "movdir64b": "movdir64b", "clflushopt": "clflushopt",
    "clwb": "clwb", "avx": "avx", "avx2": "avx2", "fma": "fma", "f16c": "f16c", "vaes": "vaes",
    "vpclmulqdq": "vpclmulqdq", "avx_vnni": "avx_vnni",
    "avx512f": "avx512f", "avx512vl": "avx512vl", "avx512bw": "avx512bw", "avx512dq": "avx512dq",
    "avx512cd": "avx512cd", "avx512ifma": "avx512ifma", "avx512vbmi": "avx512vbmi",
    "avx512_vbmi2": "avx512_vbmi2", "avx512_vnni": "avx512_vnni", "avx512_bitalg": "avx512_bitalg",
    "avx512_vpopcntdq": "avx512_vpopcntdq", "avx512_vp2intersect": "avx512_vp2intersect",
    "avx512_bf16": "avx512_bf16", "avx512_fp16": "avx512_fp16",
    "amx_tile": "amx_tile", "amx_bf16": "amx_bf16", "amx_int8": "amx_int8",
}
LEGACY_EXT = {"popcnt", "lzcnt", "tzcnt", "andn", "bextr", "blsi", "blsmsk", "blsr", "bzhi", "pdep",
              "pext", "mulx", "rorx", "sarx", "shlx", "shrx", "adcx", "adox", "movbe", "crc32",
              "rdrand", "rdseed", "rdpid", "movdiri", "movdir64b", "clflushopt", "clwb",
              "ldtilecfg", "sttilecfg", "tilerelease", "tilezero", "tileloadd", "tilestored"}
_REG = re.compile(r"%(?:[xyz]mm\d+|k[0-7]|tmm[0-7])\b")


@dataclass(frozen=True)
class Inventory:
    required: frozenset[str]           # linux flag names
    complete: bool
    unknown: tuple[str, ...]           # instructions no single extension accepts
    per_instruction: dict              # instruction -> sorted requirement (linux names)
    instructions_examined: int
    assembler_unsupported: tuple[str, ...] = ()   # gas extensions this binutils does not know

    def to_json(self) -> dict:
        return {"required": sorted(self.required), "complete": self.complete,
                "unknown": list(self.unknown),
                "assembler_unsupported": list(self.assembler_unsupported),
                "instructions_examined": self.instructions_examined,
                "per_instruction": self.per_instruction}


def normalize_insn(raw: str) -> str | None:
    """objdump instruction text -> normalized form, or None if it is not an extension instruction."""
    ins = re.sub(r"\s+", " ", raw.split("#", 1)[0].strip())
    if not ins or "<" in ins:
        return None
    mnem = ins.split(" ", 1)[0].lstrip("{").split("}")[-1]
    if _REG.search(ins) or ins.startswith("{") or mnem.rstrip("lqwb") in LEGACY_EXT or mnem in LEGACY_EXT:
        return ins
    return None


def _objdump(binary: Path, symbol: str | None = None) -> str:
    od = shutil.which("objdump")
    if od is None:
        raise RuntimeError("ISA_INVENTORY_NO_OBJDUMP")
    cmd = [od, "-d", "--no-show-raw-insn", "-M", "suffix", str(binary)]
    if symbol:
        cmd.insert(2, f"--disassemble={symbol}")
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def _disassemble(binary: Path) -> list[str]:
    insns = set()
    for line in _objdump(binary).splitlines():
        m = re.match(r"\s+[0-9a-f]+:\t(.*)$", line)
        if m and (ins := normalize_insn(m.group(1))):
            insns.add(ins)
    return sorted(insns)


def library_instructions(binary: str | Path) -> list[tuple[str, int, int, str]]:
    """[(symbol, address, next_address, normalized_insn)] for ALL extension instructions of a
    binary, attributed to the enclosing symbol (entry wrappers often call internal kernels)."""
    rows, cur, prev = [], None, None
    for line in _objdump(Path(binary)).splitlines():
        h = re.match(r"^([0-9a-f]+) <([^>]+)>:$", line)
        if h:
            cur, prev = h.group(2), None
            continue
        m = re.match(r"\s+([0-9a-f]+):\t(.*)$", line)
        if not m:
            continue
        a = int(m.group(1), 16)
        if prev is not None:
            rows.append((prev[0], prev[1], a, prev[2]))
            prev = None
        ins = normalize_insn(m.group(2))
        if ins:
            prev = (cur, a, ins)
    return rows


def symbol_instructions(binary: str | Path, symbol: str) -> list[tuple[int, int, str]]:
    """[(address, next_address, normalized_insn)] for the extension instructions of ONE symbol.
    next_address is the address of the following instruction (for single-step confirmation)."""
    rows, addrs = [], []
    for line in _objdump(Path(binary), symbol).splitlines():
        m = re.match(r"\s+([0-9a-f]+):\t(.*)$", line)
        if m:
            addrs.append((int(m.group(1), 16), m.group(2)))
    for k, (a, raw) in enumerate(addrs):
        ins = normalize_insn(raw)
        if ins and k + 1 < len(addrs):
            rows.append((a, addrs[k + 1][0], ins))
    return rows


def _rejected(lines: list[str], march: str, workdir: Path) -> set[int]:
    src = workdir / "in.s"
    src.write_text("\n".join(lines) + "\n")
    p = subprocess.run(["as", "--64", f"-march={march}", "-o", str(workdir / "o.o"), str(src)],
                       capture_output=True, text=True)
    bad = set()
    for m in re.finditer(r":(\d+): Error", p.stderr):
        bad.add(int(m.group(1)) - 1)
    if p.returncode != 0 and not bad:
        raise RuntimeError(f"ISA_INVENTORY_ASSEMBLER_FAILURE:{p.stderr[-400:]}")
    return bad


def _supported_extensions(workdir: Path) -> tuple[list[str], list[str], list[str]]:
    """Returns (known, knockable, unsupported).

    Older binutils (2.38, Ubuntu 22.04) abort on an unknown `-march=+ext` and know no
    `+noX` form for many extensions (popcnt, gfni, ...). Unknown extensions are left out
    of FULL and reported; an instruction needing one becomes UNKNOWN (fail closed).
    Extensions known but not knockable are handled by the single-extension fallback in
    inventory()."""
    src = workdir / "empty.s"
    src.write_text("")

    def ok(m: str) -> bool:
        return subprocess.run(["as", "--64", f"-march={m}", "-o", str(workdir / "e.o"), str(src)],
                              capture_output=True, text=True).returncode == 0

    known, knock, bad = [], [], []
    for x in GAS2LINUX:
        if not ok(f"generic64+{x}"):
            bad.append(x)
            continue
        known.append(x)
        if ok(f"generic64+{x}+no{x}"):
            knock.append(x)
    return known, knock, bad


def inventory(binary: str | Path) -> Inventory:
    """Knock-out method: under FULL = generic64 + every known extension, an instruction
    requires X iff it is rejected under FULL+noX (gas also disables everything that depends
    on X). This needs no hand-written dependency table, which proved unsafe: gas lets e.g.
    `+vaes` imply AVX2, so a single-extension intersection under-reported AVX2."""
    return analyze(_disassemble(Path(binary)))


def analyze(lines: list[str]) -> Inventory:
    """Knock-out + sufficiency analysis of normalized instruction lines (see inventory())."""
    if shutil.which("as") is None:
        raise RuntimeError("ISA_INVENTORY_NO_ASSEMBLER")
    lines = sorted(set(lines))
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        exts, knockable, unsupported = _supported_extensions(w)
        full = "generic64+" + "+".join(exts)
        base_bad = _rejected(lines, "generic64", w) if lines else set()
        full_bad = _rejected(lines, full, w) if lines else set()
        needs: dict[int, set[str]] = {i: set() for i in base_bad - full_bad}
        for x in knockable:
            for i in _rejected(lines, f"{full}+no{x}", w) & needs.keys():
                needs[i].add(GAS2LINUX[x])
        # Fallback for extensions this gas cannot knock out: an instruction with no
        # knock-out witness that exactly ONE such extension accepts on its own needs it.
        # Several candidates -> ambiguous -> stays empty -> UNKNOWN (fail closed).
        method = {i: "knockout" for i in needs if needs[i]}
        alone_only = [x for x in exts if x not in knockable]
        empty = sorted(i for i in needs if not needs[i])
        if empty and alone_only:
            sub = [lines[i] for i in empty]
            cands: dict[int, list[str]] = {i: [] for i in empty}
            for x in alone_only:
                rej = _rejected(sub, f"generic64+{x}", w)
                for k, i in enumerate(empty):
                    if k not in rej:
                        cands[i].append(x)
            for i, c in cands.items():
                if len(c) == 1:
                    needs[i].add(GAS2LINUX[c[0]])
                    method[i] = "single_extension_fallback"
        # Sufficiency witness (closes an under-reporting hole found by a negative control):
        # knock-out only proves NECESSITY of each found extension. If the table lacks an
        # extension E that some other table entry implies in gas, an E-instruction would be
        # reported as needing only E's prerequisites. So every attributed instruction must
        # assemble under generic64 + exactly its attributed extensions; otherwise UNKNOWN.
        lin2gas = {v: k for k, v in GAS2LINUX.items()}
        groups: dict[frozenset, list[int]] = {}
        for i, names in needs.items():
            if names:
                groups.setdefault(frozenset(names), []).append(i)
        for names, idx in groups.items():
            march = "generic64+" + "+".join(sorted(lin2gas[n] for n in names))
            rej = _rejected([lines[i] for i in idx], march, w)
            for k in rej:
                needs[idx[k]] = set()
                method[idx[k]] = "insufficient"
    per, req = {}, set()
    for i, names in sorted(needs.items()):
        if not names:   # rejected by baseline, accepted by FULL, but no single knock-out rejects it
            full_bad.add(i)  # -> ambiguous (alternative encodings); treat as unknown, fail closed
            continue
        per[lines[i]] = {"needs": sorted(names), "method": method[i]}
        req.update(names)
    unknown = tuple(lines[i] for i in sorted(full_bad & base_bad))
    return Inventory(frozenset(req), not unknown, unknown, per, len(lines), tuple(unsupported))
