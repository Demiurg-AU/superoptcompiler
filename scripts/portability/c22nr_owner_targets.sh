#!/bin/bash
# C22-NR owner step: TARGET characterizations of THIS machine's cross sysroots (never the x86 ones), with receipts,
# then the 280-cell target matrix. Run from a clean worktree of the commit named in the cloud report.
#   bash scripts/portability/c22nr_owner_targets.sh OUT_DIR
# Existing files are never overwritten: a characterization whose file for the current target conditions already
# exists is reused only if its receipt is valid (otherwise it is reproduced, which writes the receipt or reports
# MISMATCH). Results: OUT_DIR/target-chars.jsonl, OUT_DIR/target-matrix.json, OUT_DIR/SHA256SUMS.
set -u
OUT=${1:?out dir}; mkdir -p "$OUT"
[ -e "$OUT/target-matrix.json" ] && { echo "REFUSED: $OUT/target-matrix.json exists (results are never overwritten)"; exit 90; }
python3 - "$OUT" <<'PY'
import json, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
from runtime import numeric_characterization as ch
from runtime.numeric_characterization import provenance as pv
log = []
for tri in ("aarch64-linux-gnu", "riscv64-linux-gnu"):
    cond = ch.target_conditions(tri)
    if cond is None:
        log.append({"triple": tri, "status": "SYSROOT_OR_CROSS_GCC_MISSING"}); continue
    for kind, mod in (("expf_rel", "run_target"), ("exp_rel_f64", "run_target_f64")):
        f = ch.DATA / f"{kind}-target-{tri}-{ch.target_key(cond)}.json"
        if not f.exists():
            r = subprocess.run([sys.executable, "-m", f"runtime.numeric_characterization.{mod}", tri], capture_output=True, text=True)
            log.append({"triple": tri, "kind": kind, "produce_rc": r.returncode, "tail": (r.stdout + r.stderr)[-300:]})
            if r.returncode:
                continue
        rec = ch._read_valid(f)
        ok, why = pv.check(f, rec) if rec else (False, "INVALID")
        log.append({"triple": tri, "kind": kind, "file": f.name, **({"status": "RECEIPT_VALID"} if ok else pv.reproduce(f))})
(out / "target-chars.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in log) + "\n")
print(json.dumps(log, indent=1, default=str))
PY
python3 scripts/portability/cross_matrix.py "$OUT/target-matrix.json" targets | tee "$OUT/target-matrix-summary.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo "DONE: $OUT"
