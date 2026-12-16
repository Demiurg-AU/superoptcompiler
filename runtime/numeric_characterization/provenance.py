"""C-23 CHAR-PROVENANCE-01: a characterization is usable only through a host-local REPRODUCTION RECEIPT.

A file in data/ is a claim: "this program measured these maxima over this input range in this environment".
Its own 'conditions' field is self-declared and can be copied or edited (counterexamples CE-1/CE-2 in
evidence/portability/CLOUD3/C-23). A file checksum only proves the bytes did not change, not that the numbers
were measured here. A receipt is written only after the measurement has been RE-EXECUTED on this host and every
measured field equals the file:

  rig exp kinds          C-21 ranged engine (different code path and shard order than the producer)
  silu / fused_swiglu    the producing function run.exhaustive_unary (rebuilds and re-measures the kernel)
  expf_rel, *_wide       run.expf_rho, run_wide.glibc_wide / numpy_wide
  *-target-*             run_target (qemu-user) for the target triple

The receipt binds: file name and sha256, host conditions (or target conditions), program digest (producer sources,
kernel emitter, reference enclosure), domain and input count, the reproduced values; it is authenticated with
HMAC-SHA256 under a host-local key (created on first use, mode 0600, outside the repository). A receipt from another
host, for other bytes, or for another program digest is refused. Files marked synthetic are never loadable.

Threat model limit: whoever can write the host key can forge receipts on that host.

    python3 -m runtime.numeric_characterization.provenance reproduce FILE [FILE...]   # writes receipts
    python3 -m runtime.numeric_characterization.provenance status
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_NC = "runtime/numeric_characterization/"
PROGRAM_FILES = {                          # the code that produces / reproduces each kind of measurement
    "rig": (_NC + "run_rigorous.py", _NC + "ranged.py", "verifier/rigorous_exp.c", "verifier/rigorous_exp.py"),
    "unary": (_NC + "run.py", "runtime/universal_kernel.py"),
    "expf_rel": (_NC + "run.py", _NC + "expf_rel.c"),
    "wide": (_NC + "run_wide.py", _NC + "expf_rel.c"),
    "target": (_NC + "run_target.py", _NC + "expf_rel_target.c"),
    "target_f64": (_NC + "run_target_f64.py", _NC + "exp_rel_f64_target.c"),     # C22-NR
}


def program_group(name: str, kind: str) -> str:
    if "-target-" in name:
        return "target_f64" if name.startswith("exp_rel_f64-") else "target"
    if kind in RIG:
        return "rig"
    if kind in ("silu", "fused_swiglu"):
        return "unary"
    if kind == "expf_rel":
        return "expf_rel"
    return "wide"


RIG = {"expf_rel_rig": ("glibc_expf32", "neg4"), "expf_rel_wide_rig": ("glibc_expf32", "wide"),
       "np_expf32_rel_wide_rig": ("numpy_expf32", "wide")}


def store() -> Path:
    d = Path(os.environ.get("SUPEROPT_RECEIPT_DIR") or Path.home() / ".local" / "share" / "superopt" / "char-receipts")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _key() -> bytes:
    p = store() / "host.key"
    if not p.exists():
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(32))
    return p.read_bytes()


def program_digest(group: str) -> str:
    h = hashlib.sha256(group.encode())
    for rel in PROGRAM_FILES[group]:
        p = ROOT / rel
        h.update(rel.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<missing>") + b"\0")
    return h.hexdigest()


def _mac(body: dict) -> str:
    return hmac.new(_key(), json.dumps(body, sort_keys=True, default=str).encode(), hashlib.sha256).hexdigest()


def _receipt_path(name: str) -> Path:
    return store() / (name + ".receipt.json")


def _env_of(name: str, rec: dict) -> dict:
    from runtime import numeric_characterization as ch
    if "-target-" in name:
        tri = name.split("-target-")[1].rsplit("-", 1)[0]
        return {"target": ch.target_conditions(tri)}
    c = ch.machine_conditions()
    return {"host": {k: c.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")}}


def check(path: Path, rec: dict) -> tuple[bool, str]:
    """Is `path` (parsed as rec) backed by a valid receipt of THIS host for THIS program? (ok, reason)"""
    if rec.get("synthetic"):
        return False, "SYNTHETIC"
    rp = _receipt_path(path.name)
    try:
        r = json.loads(rp.read_text())
    except (OSError, ValueError):
        return False, "NO_RECEIPT"
    body = {k: v for k, v in r.items() if k != "hmac"}
    if not hmac.compare_digest(r.get("hmac", ""), _mac(body)):
        return False, "RECEIPT_NOT_FROM_THIS_HOST_KEY"
    if body.get("file_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        return False, "FILE_CHANGED_AFTER_RECEIPT"
    if body.get("program_digest") != program_digest(program_group(path.name, rec.get("kind") or path.name.split("-")[0])):
        return False, "PROGRAM_CHANGED_AFTER_RECEIPT"
    if body.get("environment") != _env_of(path.name, rec):
        return False, "ENVIRONMENT_DIFFERS_FROM_RECEIPT"
    return True, "OK"


# ---- reproduction ----

def _bits(x: float) -> int:
    import numpy as np
    return int(np.array(x, np.float32).view(np.uint32))


def _reproduce_rig(kind: str, rec: dict, workers: int) -> tuple[dict, list[str]]:
    from runtime.numeric_characterization import ranged as rg
    engine, dom = RIG[kind]
    if dom == "neg4":
        domain = [(0, 0), (0x80000000, 0x80000000 | _bits(4.0))]
        expect_inputs = rec["inputs"]
    else:
        domain = rg.domain(64.0)
        # the glibc producer enumerates [-64,0] and [0,64]; both contain +0 and -0, so they are counted twice there
        expect_inputs = rec["inputs"] - (2 if engine == "glibc_expf32" else 0)
    with tempfile.TemporaryDirectory(prefix="superopt-repro-") as td:
        r = rg.execute(engine, Path(td), domain, 22, workers)
    bad = []
    if r.get("status") != "COMPLETE":
        bad.append(f"status:{r.get('status')}")
    if r.get("inputs") != expect_inputs:
        bad.append(f"inputs:{r.get('inputs')}!={expect_inputs}")
    if r.get("max_rel_error") != rec["max_rel_error"]:
        bad.append(f"max_rel_error:{r.get('max_rel_error')}!={rec['max_rel_error']}")
    at = rec.get("at") if "at" in rec else max(rec.get("parts", [{}]), key=lambda p: p.get("max_rel_error", 0)).get("at")
    if at is not None and r.get("at") != at:
        bad.append(f"at:{r.get('at')}!={at}")
    return {"method": f"ranged:{engine}", "inputs": r.get("inputs"), "max_rel_error": r.get("max_rel_error"),
            "at": r.get("at"), "shard_digest": r.get("shard_digest")}, bad


def _compare(new: dict, rec: dict, skip=("seconds", "conditions", "tool_run_py_sha256")) -> list[str]:
    bad = []
    for k, v in rec.items():
        if k in skip:
            continue
        if k.startswith(("max_", "inputs", "at", "kernel_so_sha256", "inexact", "domain", "kind", "profile")) and new.get(k) != v:
            bad.append(f"{k}:{new.get(k)!r}!={v!r}")
    return bad


def reproduce(path: Path, workers: int = 2) -> dict:
    from runtime import numeric_characterization as ch
    path = Path(path)
    rec = ch._read_valid(path)
    if rec is None:
        return {"file": path.name, "status": "REFUSED:UNREADABLE_OR_INVALID"}
    if rec.get("synthetic"):
        return {"file": path.name, "status": "REFUSED:SYNTHETIC"}
    name, kind = path.name, rec.get("kind") or path.name.split("-")[0]
    t0 = time.time()
    if "-target-" in name:
        tri = name.split("-target-")[1].rsplit("-", 1)[0]
        if rec["conditions"] != ch.target_conditions(tri):
            return {"file": name, "status": "REFUSED:TARGET_CONDITIONS_DIFFER"}
        if name.startswith("exp_rel_f64-"):         # C22-NR
            from runtime.numeric_characterization import run_target_f64 as rt
            keys, method = ("inputs", "max_rel_error_upper"), "run_target_f64"
        else:
            from runtime.numeric_characterization import run_target as rt
            keys, method = ("inputs", "max_rel_error"), "run_target"
        with tempfile.TemporaryDirectory() as td:
            real_data = rt.DATA
            rt.DATA = Path(td)                       # the reproduction never writes into data/
            try:
                new = rt.characterize(tri, Path(td))
            finally:
                rt.DATA = real_data
        bad = _compare(new, rec, skip=("seconds", "conditions", "exe_sha256"))
        repro = {k: new.get(k) for k in keys}
    else:
        cur = ch.machine_conditions()
        if any(rec["conditions"].get(k) != cur.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")):
            return {"file": name, "status": "REFUSED:FILE_CONDITIONS_ARE_NOT_THIS_HOST"}
        if kind in RIG:
            repro, bad = _reproduce_rig(kind, rec, workers)
            method = repro["method"]
        elif kind in ("silu", "fused_swiglu"):
            from runtime.numeric_characterization import run
            new = run.exhaustive_unary(kind, rec["profile"])
            bad, method = _compare(new, rec), "run.exhaustive_unary"
            repro = {k: new.get(k) for k in new if k.startswith("max_") or k in ("inputs", "kernel_so_sha256")}
        elif kind == "expf_rel":
            from runtime.numeric_characterization import run
            new = run.expf_rho()
            bad, method = _compare(new, rec), "run.expf_rho"
            repro = {k: new.get(k) for k in ("inputs", "max_rel_error", "at")}
        elif kind in ("expf_rel_wide", "np_expf32_rel_wide"):
            from runtime.numeric_characterization import run_wide
            if kind == "expf_rel_wide":
                with tempfile.TemporaryDirectory() as td:
                    new = run_wide.glibc_wide(Path(td))
            else:
                new = run_wide.numpy_wide()
            bad, method = _compare(new, rec, skip=("seconds", "conditions", "numpy_simd")), f"run_wide:{kind}"
            repro = {k: new.get(k) for k in new if k.startswith("max_") or k in ("inputs", "at")}
        else:
            return {"file": name, "status": f"NOT_TESTED:NO_REPRODUCER:{kind}"}
    res = {"file": name, "kind": kind, "method": method, "seconds": round(time.time() - t0, 1), "reproduced": repro}
    if bad:
        return res | {"status": "MISMATCH", "differences": bad}
    body = {"file": name, "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "environment": _env_of(name, rec), "program_digest": program_digest(program_group(name, kind)),
            "program_files": list(PROGRAM_FILES[program_group(name, kind)]), "method": method,
            "reproduced": repro, "domain": rec.get("domain"), "inputs": rec.get("inputs"),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rp = _receipt_path(name)
    fd, tmp = tempfile.mkstemp(dir=rp.parent)
    with os.fdopen(fd, "w") as f:
        json.dump(body | {"hmac": _mac(body)}, f, sort_keys=True, indent=1, default=str)
    os.replace(tmp, rp)
    return res | {"status": "RECEIPT_WRITTEN", "receipt": str(rp)}


def status() -> list[dict]:
    from runtime import numeric_characterization as ch
    out = []
    for f in sorted(ch.DATA.glob("*.json")):
        rec = ch._read_valid(f)
        ok, why = check(f, rec) if rec is not None else (False, "INVALID")
        out.append({"file": f.name, "usable": ok, "reason": why})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "reproduce":
        for a in sys.argv[2:]:
            print(json.dumps(reproduce(Path(a))), flush=True)
    elif sys.argv[1] == "status":
        print(json.dumps(status(), indent=1))
