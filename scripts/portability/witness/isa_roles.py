_COMPUTE_MNEMONICS = (
    "vadd", "vsub", "vmul", "vdiv", "vfmadd", "vfmsub", "vfnmadd", "vfnmsub",
    "vpmull", "vpmuludq", "vpadd", "vpsub", "vpternlog", "vpxor", "vpand", "vpor",
    "vmax", "vmin", "vreduce", "vdpbf16ps", "vcvt", "vpermi2", "vshuf", "vrcp", "vrsqrt",
)


def classify_isa_role(ins: str) -> str:
    low = ins.strip().lower()
    mnem = low.split()[0] if low.split() else ""
    if any(mnem.startswith(p) for p in ("vmovdqu", "vmovdqa", "vmovupd", "vmovups", "vmovnt", "vscatter", "vpmov")):
        if low.endswith(")") or "scatter" in mnem:
            return "ISA_OUTPUT_STORE"
    if any(mnem.startswith(p) for p in _COMPUTE_MNEMONICS):
        return "ISA_COMPUTATION"
    return "ISA_EXECUTION"
