"""OWNER-NATIVE-04 step: characterizations of THIS machine, resumable, coverage-checked, receipted, archived.

    python3 scripts/portability/on04_characterize.py RUN_DIR

1. produce: every machine-conditional kind with the unchanged producers (run.py, run_wide.py, run_rigorous.py);
   a kind whose file for THIS machine's conditions key already exists is skipped (resume after interruption: files
   are written atomically by the producers, a half-written file cannot exist under its final name);
2. reproduce: runtime.numeric_characterization.provenance re-executes every file of this key and writes a
   host-local receipt (files with a valid receipt are skipped -> resumable); the reproduction compares the input
   count with the full domain (coverage) and every measured maximum;
3. summary RUN_DIR/characterization-summary.json; archive RUN_DIR/characterizations.tgz with the data files and
   the receipts (never the host key)."""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PRODUCERS = [("expf_rel", ["run", "expf"])] + \
    [(f"{k}-{p}", ["run", k, p]) for k in ("silu", "swiglu") for p in ("avx512_generic", "avx2_generic", "scalar_c")] + \
    [("expf_rel_wide", ["run_wide"]), ("expf_rel_rig", ["run_rigorous"])]
KIND_FILES = {"expf_rel": ["expf_rel"], "expf_rel_wide": ["expf_rel_wide", "np_expf32_rel_wide"],
              "expf_rel_rig": ["expf_rel_rig", "expf_rel_wide_rig", "np_expf32_rel_wide_rig"]}


def main(run_dir: Path) -> dict:
    from runtime import numeric_characterization as ch
    from runtime.numeric_characterization import provenance as pv
    run_dir.mkdir(parents=True, exist_ok=True)
    key = ch.conditions_key()
    log = []
    for tag, args in PRODUCERS:
        names = KIND_FILES.get(tag) or [tag.replace("swiglu", "fused_swiglu")]
        present = all((ch.DATA / f"{n}-{key}.json").exists() for n in names)
        if present:
            log.append({"producer": tag, "status": "SKIPPED_PRESENT"})
            continue
        r = subprocess.run([sys.executable, "-m", f"runtime.numeric_characterization.{args[0]}", *args[1:]],
                           cwd=ROOT, capture_output=True, text=True)
        log.append({"producer": tag, "rc": r.returncode, "tail": (r.stdout + r.stderr)[-300:]})
        if r.returncode:
            break
    rows = []
    for f in sorted(ch.DATA.glob(f"*-{key}.json")):
        rec = ch._read_valid(f)
        ok, why = pv.check(f, rec) if rec else (False, "INVALID")
        rows.append(pv.reproduce(f) | {"previous": "RECEIPT_VALID"} if not ok else
                    {"file": f.name, "status": "RECEIPT_VALID_SKIPPED"})
    expected = {f"{n}-{key}.json" for v in KIND_FILES.values() for n in v} | {"expf_rel-" + key + ".json"} | \
        {f"{k}-{p}-{key}.json" for k in ("silu", "fused_swiglu") for p in ("avx512_generic", "avx2_generic", "scalar_c")}
    have_receipt = {r["file"] for r in rows if r["status"] in ("RECEIPT_WRITTEN", "RECEIPT_VALID_SKIPPED")}
    summary = {"conditions_key": key, "producers": log, "reproduction": rows,
               "complete": expected <= have_receipt, "missing": sorted(expected - have_receipt)}
    (run_dir / "characterization-summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with tarfile.open(run_dir / "characterizations.tgz", "w:gz") as t:
        for f in sorted(ch.DATA.glob(f"*-{key}.json")):
            t.add(f, arcname=f"data/{f.name}")
        for f in sorted(pv.store().glob("*.receipt.json")):
            t.add(f, arcname=f"receipts/{f.name}")              # host.key is never archived
    return summary


if __name__ == "__main__":
    s = main(Path(sys.argv[1]))
    print(json.dumps({"complete": s["complete"], "missing": s["missing"]}))
    sys.exit(0 if s["complete"] else 1)
