"""gdb script (PORT-02d, witness I). Run as:
  gdb -q -batch -x gdb_isa.py --args <python> -m pytest -q -p no:cacheprovider <nodeid>
Env: WITNESS_GDB_SYMBOLS (JSON list of symbol names called in the record run),
     WITNESS_ISA_PREFIXES (JSON list, e.g. ["avx512"]), WITNESS_GDB_OUT (result JSON),
     WITNESS_REPO (repo root, for runtime.hw.isa_inventory).
For every non-system shared library loaded, the target symbols' instructions whose gas-oracle
requirement contains a required prefix get a breakpoint at load_base + address. On a hit the
instruction is single-stepped: EXECUTED only if the pc arrives at the next instruction with no
signal (reached-but-faulted = REACHED_ONLY, F08). One confirmed instruction per symbol suffices;
its breakpoints are then removed to keep the run cheap."""
import json
import os
import sys

import gdb

sys.path.insert(0, os.environ["WITNESS_REPO"])
from runtime.hw.isa_inventory import analyze, library_instructions  # noqa: E402

sys.path.insert(0, os.path.join(os.environ["WITNESS_REPO"], "scripts", "portability", "witness"))
from superopt_witness_plugin import is_kernel_library  # noqa: E402
from isa_roles import classify_isa_role as _classify_isa_role  # noqa: E402

SYMS = set(json.loads(os.environ.get("WITNESS_GDB_SYMBOLS", "[]")))
PREFIXES = tuple(json.loads(os.environ.get("WITNESS_ISA_PREFIXES", '["avx512"]')))
OUT = os.environ["WITNESS_GDB_OUT"]
result = {"symbols": {}, "libraries_seen": [], "errors": []}
bps: dict[int, dict] = {}          # address -> {"bp", "symbol", "next", "insn", "lib"}
seen_libs: set[str] = set()


def _base(lib: str) -> int | None:
    pid = gdb.selected_inferior().pid
    real = os.path.realpath(lib)
    try:
        for line in open(f"/proc/{pid}/maps"):
            parts = line.split()
            if len(parts) >= 6 and os.path.realpath(parts[5]) == real and int(parts[2], 16) == 0:
                return int(parts[0].split("-")[0], 16)
    except OSError as e:
        result["errors"].append(f"maps:{e}")
    return None


_COMPUTE_MNEMONICS = (
    "vadd", "vsub", "vmul", "vdiv", "vfmadd", "vfmsub", "vfnmadd", "vfnmsub",
    "vpmull", "vpmuludq", "vpadd", "vpsub", "vpternlog", "vpxor", "vpand", "vpor",
    "vmax", "vmin", "vreduce", "vdpbf16ps", "vcvt", "vpermi2", "vshuf", "vrcp", "vrsqrt",
)

def _classify_isa_role(ins: str) -> str:
    low = ins.strip().lower()
    mnem = low.split()[0] if low.split() else ""
    if any(mnem.startswith(p) for p in ("vmovdqu", "vmovdqa", "vmovupd", "vmovups", "vmovnt", "vscatter", "vpmov")):
        if low.endswith(")") or "scatter" in mnem:
            return "ISA_OUTPUT_STORE"
    if any(mnem.startswith(p) for p in _COMPUTE_MNEMONICS):
        return "ISA_COMPUTATION"
    return "ISA_EXECUTION"

def _arm(lib: str):
    """Arm every required-ISA instruction of a kernel library (all symbols: an entry wrapper such as
    _mlir_ciface_kernel calls the internal kernel). SYMS (entry points called) are recorded for context."""
    base = _base(lib)
    if base is None:
        return
    try:
        rows = library_instructions(lib)
    except Exception as e:   # noqa: BLE001
        result["errors"].append(f"objdump:{lib}:{e}")
        return
    if not rows:
        return
    inv = analyze([r[3] for r in rows])
    key = os.path.basename(lib)
    rec = result["symbols"].setdefault(key, {"lib": lib, "entry_symbols_called": sorted(SYMS),
                                             "required_isa_instructions": 0, "status": "NOT_REACHED",
                                             "evidence": None, "isa_breakdown": {"ISA_EXECUTION": None, "ISA_COMPUTATION": None, "ISA_OUTPUT_STORE": None}, "inventory_complete": inv.complete})
    for sym, addr, nxt, ins in rows:
        needs = (inv.per_instruction.get(ins) or {}).get("needs", [])
        if any(n.startswith(PREFIXES) for n in needs):
            rec["required_isa_instructions"] += 1
            a = base + addr
            if a not in bps:
                bp = gdb.Breakpoint(f"*{a:#x}", internal=True)
                bps[a] = {"bp": bp, "key": key, "next": base + nxt, "insn": ins, "symbol": sym, "role": _classify_isa_role(ins)}


def _scan_new_libs():
    for so in gdb.objfiles():
        lib = so.filename
        if lib and lib not in seen_libs and ".so" in os.path.basename(lib):
            seen_libs.add(lib)
            if is_kernel_library(lib):
                result["libraries_seen"].append(lib)
                _arm(lib)


def _drop(key, role=None):
    for a in [a for a, v in bps.items() if v["key"] == key and (role is None or v.get("role") == role)]:
        bps[a]["bp"].delete()
        del bps[a]


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set breakpoint pending on")
for sig in ("SIGCHLD", "SIGPIPE", "SIGALRM", "SIGUSR1", "SIGUSR2", "SIGWINCH"):
    gdb.execute(f"handle {sig} nostop noprint pass")
gdb.execute("set stop-on-solib-events 1")
gdb.execute("run", to_string=True)
steps = 0
while gdb.selected_inferior().pid and steps < 100000:
    steps += 1
    frame_pc = None
    try:
        frame_pc = int(gdb.parse_and_eval("$pc"))
    except gdb.error:
        break
    _scan_new_libs()
    if frame_pc in bps:
        info = bps[frame_pc]
        rec = result["symbols"][info["key"]]
        try:
            out = gdb.execute("stepi", to_string=True)
            pc2 = int(gdb.parse_and_eval("$pc"))
            sig = "signal" in out.lower() and "SIG" in out
            if pc2 == info["next"] and not sig:
                ev_obj = {"insn": info["insn"], "symbol": info["symbol"], "addr": hex(frame_pc), "next_pc": hex(pc2)}
                rec["status"] = "EXECUTED"
                if rec["evidence"] is None:
                    rec["evidence"] = ev_obj
                role = info.get("role", "ISA_EXECUTION")
                rec["isa_breakdown"]["ISA_EXECUTION"] = rec["isa_breakdown"]["ISA_EXECUTION"] or ev_obj
                if role in rec["isa_breakdown"] and rec["isa_breakdown"][role] is None:
                    rec["isa_breakdown"][role] = ev_obj
                _drop(info["key"], role=role)
            else:
                rec["status"] = "REACHED_ONLY"
                rec["evidence"] = {"insn": info["insn"], "addr": hex(frame_pc), "after_step": hex(pc2), "out": out[-200:]}
                _drop(info["key"])
        except gdb.error as e:
            rec["status"] = "REACHED_ONLY"
            rec["evidence"] = {"insn": info["insn"], "error": str(e)[-200:]}
            _drop(info["key"])
    try:
        out = gdb.execute("continue", to_string=True)
    except gdb.error:
        break
    if "exited" in out:
        break
result["exit"] = "ok"
with open(OUT, "w") as f:
    json.dump(result, f, indent=1)
