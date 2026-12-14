"""Witness harness (PORT-02d). For each test id evaluates the preregistered witnesses
B, L, C, I, K, M, N (see evidence/portability/PORT-02d/expected-transitions.json):

  1 record run   (WITNESS_MODE=record)   -> L, C, B, N, written roles
  2 knock-out    (WITNESS_MODE=knockout) -> K: test must FAIL/ERROR without the kernel
  3 perturbation (WITNESS_MODE=perturb)  -> M: test must FAIL for EACH written role
  4 gdb          (gdb_isa.py)            -> I: required-ISA instruction reached AND stepped

Static analysis can only make I FAIL (called symbol has no required-ISA instruction); it never
makes a witness PASS. Missing gdb -> I = NOT_TESTED (-> PASS_SCOPED, never PASS).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASS, FAIL, NOT_TESTED = "PASS", "FAIL", "NOT_TESTED"


def _pytest(repo: Path, ids: list[str], env_extra: dict, log: Path, extra_paths=()) -> int:
    env = dict(os.environ, WITNESS_LOG=str(log), **env_extra)
    env["PYTHONPATH"] = os.pathsep.join([str(repo), str(HERE), *map(str, extra_paths)])
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "superopt_witness_plugin",
                        *ids], cwd=repo, env=env, capture_output=True, text=True, timeout=7200)
    log.with_suffix(".pytest.log").write_text(f"rc={p.returncode}\n--- stdout\n{p.stdout[-20000:]}\n--- stderr\n{p.stderr[-5000:]}")
    return p.returncode


def _events(log: Path) -> dict[str, list[dict]]:
    ev = defaultdict(list)
    if log.exists():
        for line in log.read_text().splitlines():
            e = json.loads(line)
            ev[e.get("nodeid")].append(e)
    return ev


def _outcome(evs: list[dict]) -> str:
    o = [e["outcome"] for e in evs if e["event"] == "outcome"]
    return "passed" if o and all(x == "passed" for x in o) else (o[-1] if o else "missing")


def run(repo: Path, ids: list[str], isa_prefixes=("avx512",), out_dir: Path | None = None,
        extra_paths=()) -> dict:
    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="witness-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    _pytest(repo, ids, {"WITNESS_MODE": "record"}, out_dir / "record.jsonl", extra_paths)
    rec = _events(out_dir / "record.jsonl")
    _pytest(repo, ids, {"WITNESS_MODE": "knockout"}, out_dir / "knockout.jsonl", extra_paths)
    ko = _events(out_dir / "knockout.jsonl")

    roles = {t: sorted({r for e in rec.get(t, []) if e["event"] == "call" for r in e.get("written_roles", [])}) for t in ids}
    # K: a knocked-out call is logged as "call"; C/B/L use call_begin so a crashing call still counts as called
    pert: dict[str, dict[str, str]] = defaultdict(dict)
    for k in range(max((len(v) for v in roles.values()), default=0)):
        batch = {t: roles[t][k] for t in ids if len(roles[t]) > k}
        log = out_dir / f"perturb-{k}.jsonl"
        _pytest(repo, list(batch), {"WITNESS_MODE": "perturb", "WITNESS_PERTURB_ROLES": json.dumps(batch)}, log, extra_paths)
        pe = _events(log)
        for t, role in batch.items():
            applied = any(role in e.get("perturbed", []) for e in pe.get(t, []) if e["event"] == "call")
            pert[t][role] = _outcome(pe.get(t, [])) if applied else "not_applied"

    gdb = shutil.which("gdb")
    rows = {}
    for t in ids:
        evs = rec.get(t, [])
        calls = [e for e in evs if e["event"] in ("call", "call_begin")]
        loads = [e for e in evs if e["event"] == "load"]
        syms = sorted({e["symbol"] for e in calls if e.get("symbol")})
        libs = sorted({e["lib"] for e in calls})
        w: dict = {}
        w["N"] = PASS if _outcome(evs) == "passed" else FAIL
        w["TEST_PASS"] = w["N"]
        w["L"] = PASS if (loads or calls) else FAIL
        w["C"] = PASS if calls else FAIL
        w["B"] = PASS if calls and all(e.get("sha256") for e in calls) else FAIL
        ko_out = _outcome(ko.get(t, []))
        w["K"] = (NOT_TESTED if not calls else PASS if ko_out in ("failed", "error") else FAIL)
        if not roles[t]:
            w["M"] = NOT_TESTED
        else:
            res = pert[t]
            w["M"] = (PASS if all(v in ("failed", "error") for v in res.values())
                      else FAIL if any(v == "passed" for v in res.values()) else NOT_TESTED)
        if not calls:
            w["I"] = FAIL
            idet = None
        elif not gdb:
            w["I"] = NOT_TESTED
            idet = "gdb not installed"
        else:
            gout = out_dir / f"gdb-{abs(hash(t))}.json"
            env = dict(os.environ, WITNESS_GDB_SYMBOLS=json.dumps(syms), WITNESS_ISA_PREFIXES=json.dumps(list(isa_prefixes)),
                       WITNESS_GDB_OUT=str(gout), WITNESS_REPO=str(_repo_root()),
                       PYTHONPATH=os.pathsep.join([str(repo), *map(str, extra_paths)]))
            subprocess.run([gdb, "-q", "-batch", "-x", str(HERE / "gdb_isa.py"), "--args", sys.executable, "-m", "pytest",
                            "-q", "-p", "no:cacheprovider", t], cwd=repo, env=env, capture_output=True, text=True, timeout=3600)
            idet = json.loads(gout.read_text()) if gout.exists() else {"error": "gdb produced no result"}
            st = [s["status"] for s in (idet.get("symbols") or {}).values()]
            has_req = any(s.get("required_isa_instructions", 0) > 0 for s in (idet.get("symbols") or {}).values())
            w["I"] = (PASS if "EXECUTED" in st else FAIL if (st or not idet.get("error")) else NOT_TESTED)
            if idet.get("symbols") is not None and not has_req and not idet.get("error"):
                w["I"] = FAIL      # static: called symbols contain no required-ISA instruction
        isa_bd = {k: v["isa_breakdown"] for k, v in ((idet.get("symbols") if isinstance(idet, dict) else {}) or {}).items() if isinstance(v, dict) and "isa_breakdown" in v}
        is_subvec = any(tok in t for tok in ("[0]", "[1]", "[7]", "[shape0]", "[shape1]"))
        rows[t] = {"witness": w, "symbols": syms, "libraries": libs,
                   "lib_sha256": sorted({e["sha256"] for e in calls if e.get("sha256")}),
                   "written_roles": roles[t], "perturbation": pert.get(t, {}), "knockout_outcome": ko_out,
                   "isa_breakdown": isa_bd, "scalar_tail_boundary": is_subvec,
                   "abstain": sorted({json.dumps({k: v for k, v in x.items() if k != "address"}, sort_keys=True)
                                      for e in calls if e["event"] == "call" for x in e.get("abstain", [])}),
                   "gdb": idet}
    (out_dir / "witness.json").write_text(json.dumps(rows, indent=1))
    return rows


def _repo_root() -> Path:
    return HERE.parents[2]


def verdict(witness: dict, required: list[str]) -> str:
    vals = [witness.get(k, NOT_TESTED) for k in required]
    if any(v == FAIL for v in vals):
        return "FAILED"
    if all(v == PASS for v in vals):
        return "WITNESSED"
    return "PASS_SCOPED"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--repo", default=str(_repo_root()))
    ap.add_argument("--isa", default="avx512")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    print(json.dumps(run(Path(a.repo), a.ids, (a.isa,), Path(a.out) if a.out else None), indent=1)[:4000])
