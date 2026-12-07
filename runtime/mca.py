import os, pathlib, re, subprocess

def analyze_so_mca(so_path, mcpu: str = "tigerlake") -> dict:
    so = pathlib.Path(so_path).resolve()
    if not so.is_file():
        return {"verdict": "ABSTAIN", "reason": "SO_NOT_FOUND"}
    env = {**os.environ, "DEBUGINFOD_URLS": ""}
    try:
        od = subprocess.run(["llvm-objdump-22", "-d", "--no-show-raw-insn", str(so)], capture_output=True, text=True, timeout=30, env=env)
        if od.returncode != 0:
            return {"verdict": "ABSTAIN", "reason": "OBJDUMP_FAILED"}
        asm = ["\t" + m.group(1).strip() for line in od.stdout.splitlines() if (m := re.match(r"^\s*[0-9a-fA-F]+:\s*(.+)$", line)) and m.group(1).strip() and not m.group(1).strip().startswith(("nop", "endbr64"))]
        if not asm:
            return {"verdict": "ABSTAIN", "reason": "NO_INSTRUCTIONS"}
        mca = subprocess.run(["llvm-mca-22", f"-mcpu={mcpu}", "-iterations=100", "-skip-unsupported-instructions=parse-failure"], input="\n".join(asm) + "\n", capture_output=True, text=True, timeout=30, env=env)
        out = mca.stdout
        cyc = re.search(r"Total Cycles:\s*(\d+)", out)
        uops = re.search(r"Total uOps:\s*(\d+)", out)
        ipc = re.search(r"IPC:\s*([0-9.]+)", out)
        rt = re.search(r"Block RThroughput:\s*([0-9.]+)", out)
        if not cyc:
            return {"verdict": "ABSTAIN", "reason": "MCA_PARSE_INCOMPLETE"}
        return {"verdict": "PASS", "mcpu": mcpu, "iterations": 100, "instruction_count": len(asm), "total_cycles": int(cyc.group(1)), "total_uops": int(uops.group(1)) if uops else None, "ipc": float(ipc.group(1)) if ipc else None, "block_rthroughput": float(rt.group(1)) if rt else None}
    except Exception as exc:
        return {"verdict": "ABSTAIN", "reason": str(exc)}
