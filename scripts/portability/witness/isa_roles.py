"""ISA instruction roles (PORT-02e F10, revised INT F10).

instruction_class(ins) is a SYNTACTIC class of an AT&T instruction (objdump), used only to choose which
instructions a causal witness may perturb:
  ARITH       arithmetic/logic producing a new value (add, mul, fma, min/max, logic that is not a zeroing idiom,
              conversions, sqrt/rcp, dot products)
  STORE       a vector move whose destination (last AT&T operand) is memory
  ZERO_IDIOM  xor/sub/andn of a register with itself (dependency-breaking zeroing; computes nothing)
  MOVE        loads, register moves, broadcasts, shuffles/permutes (data movement)
  OTHER       everything else
A class is never evidence. ISA_COMPUTATION / ISA_OUTPUT_STORE need a causal witness (gdb_isa.py causal mode).

classify_isa_role(ins) keeps the PORT-02e output names for existing callers, except that a zeroing idiom
is no longer ISA_COMPUTATION.
"""
import re

_ARITH = ("vadd", "vsub", "vmul", "vdiv", "vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vpmull", "vpmuludq",
          "vpmuldq", "vpadd", "vpsub", "vpternlog", "vpxor", "vpand", "vpor", "vxorp", "vandp", "vorp", "vmax",
          "vmin", "vpmax", "vpmin", "vreduce", "vdpbf16ps", "vpdpbusd", "vpdpwssd", "vcvt", "vrcp", "vrsqrt",
          "vsqrt", "vpmadd", "vhadd", "vphadd", "vround", "vrndscale", "vscalef", "vgetexp", "vpabs", "vpavg",
          "vpsll", "vpsrl", "vpsra")
_ZERO = ("vpxor", "vxorps", "vxorpd", "vpsub", "vsubps", "vsubpd", "vpandn", "vandnps", "vandnpd")
_STORE_MNEM = ("vmovdqu", "vmovdqa", "vmovupd", "vmovups", "vmovapd", "vmovaps", "vmovnt", "vscatter", "vpmov",
               "vmovss", "vmovsd", "vmovq", "vmovd", "vextract", "vpcompress", "vcompress")
_REG = re.compile(r"%([xyz]mm\d+)")


def _split(ins: str):
    low = ins.strip().lower()
    parts = low.split(None, 1)
    mnem = parts[0] if parts else ""
    ops = [o.strip() for o in re.split(r",(?![^()]*\))", parts[1])] if len(parts) > 1 else []
    return mnem, ops


def _is_mem(op: str) -> bool:
    return "(" in op and ")" in op


def instruction_class(ins: str) -> str:
    mnem, ops = _split(ins)
    regs = [_REG.search(o).group(1) for o in ops if _REG.search(o) and not _is_mem(o)]
    if mnem.startswith(_ZERO) and len(ops) >= 2 and len(regs) == len(ops) and len(set(regs)) == 1:
        return "ZERO_IDIOM"
    if mnem.startswith(_STORE_MNEM) and ops and _is_mem(ops[-1].split("{")[0]):
        return "STORE"
    if "scatter" in mnem:
        return "STORE"
    if mnem.startswith(_ARITH):
        return "ARITH"
    if mnem.startswith(("vmov", "vbroadcast", "vpbroadcast", "vperm", "vshuf", "vpshuf", "vunpck", "vpunpck",
                        "vinsert", "vextract", "vpalign", "vgather", "vpgather", "vblend", "vpblend")):
        return "MOVE"
    return "OTHER"


def operand_registers(ins: str) -> tuple[str | None, str | None]:
    """(first vector register operand = store source, last vector register operand = destination)."""
    mnem, ops = _split(ins)
    regs = [(_REG.search(o).group(1) if _REG.search(o) and not _is_mem(o) else None) for o in ops]
    first = next((r for r in regs if r), None)
    last = regs[-1] if regs else None
    return first, last


def classify_isa_role(ins: str) -> str:
    c = instruction_class(ins)
    if c == "STORE":
        return "ISA_OUTPUT_STORE"
    if c == "ARITH":
        return "ISA_COMPUTATION"
    return "ISA_EXECUTION"
