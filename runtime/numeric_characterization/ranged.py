"""C-21: ranged, resumable, coverage-checked exhaustive characterization of float32 exp implementations.

The domain is a list of float32 BIT-PATTERN intervals (inclusive). It is cut into fixed-size shards in a fixed
order; every shard is evaluated exhaustively against the rigorous enclosure (verifier/rigorous_exp.c, unchanged),
written atomically as soon as it finishes, checked on its own, and merged by max (exact, conservative).
There is no sampling mode: a merged result exists only when every input of the domain was evaluated.

    python3 -m runtime.numeric_characterization.ranged KIND WORK_DIR [WORKERS] [LIMIT] [SHARD_LOG2]
    KIND: numpy_expf32 | glibc_expf32

The existing scripts (run.py, run_wide.py, run_rigorous.py) and the OWNER-NATIVE-03 procedure are not touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from verifier import rigorous_exp as R

ROOT = Path(__file__).resolve().parents[2]
_EXPF_SRC = "#include <math.h>\n#include <stddef.h>\nvoid expf_values(const float*t,float*o,size_t n){for(size_t i=0;i<n;i++)o[i]=expf(t[i]);}\n"
KINDS = ("numpy_expf32", "glibc_expf32")


def _expf_lib():
    import ctypes
    tag = hashlib.sha256(_EXPF_SRC.encode()).hexdigest()[:16]
    d = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "superopt" / "expfval"
    d.mkdir(parents=True, exist_ok=True)
    so, side = d / f"libexpfval-{tag}.so", d / f"libexpfval-{tag}.sha256"
    if not (so.exists() and side.exists() and side.read_text().strip() == hashlib.sha256(so.read_bytes()).hexdigest()):
        with tempfile.TemporaryDirectory(dir=d) as td:
            (Path(td) / "e.c").write_text(_EXPF_SRC)
            t = Path(td) / "l.so"
            subprocess.run(["cc", "-O2", "-fno-builtin", "-shared", "-fPIC", str(Path(td) / "e.c"), "-o", str(t), "-lm"],
                           check=True)
            (Path(td) / "s").write_text(hashlib.sha256(t.read_bytes()).hexdigest())
            os.replace(t, so)
            os.replace(Path(td) / "s", side)
    L = ctypes.CDLL(str(so))
    P = ctypes.POINTER(ctypes.c_float)
    L.expf_values.argtypes = [P, P, ctypes.c_size_t]
    return L


def values(kind: str, t: np.ndarray) -> np.ndarray:
    if kind == "numpy_expf32":
        return np.exp(t)
    if kind == "glibc_expf32":
        import ctypes
        out = np.empty_like(t)
        P = ctypes.POINTER(ctypes.c_float)
        _expf_lib().expf_values(t.ctypes.data_as(P), out.ctypes.data_as(P), t.size)
        return out
    raise ValueError(f"UNKNOWN_KIND:{kind}")


def domain(limit: float = 64.0) -> list[tuple[int, int]]:
    """[-limit, limit] as two bit intervals: +0..+limit and -0..-limit."""
    hb = int(np.array(limit, np.float32).view(np.uint32))
    return [(0, hb), (0x80000000, 0x80000000 | hb)]


def tool_digest(kind: str) -> str:
    h = hashlib.sha256(R.SRC.read_bytes() + " ".join(R.FLAGS).encode())
    if kind == "glibc_expf32":
        h.update(_EXPF_SRC.encode())
    if kind == "numpy_expf32":
        h.update(np.__version__.encode())
    return h.hexdigest()


def plan(kind: str, dom: list[tuple[int, int]], shard_log2: int) -> dict:
    size = 1 << shard_log2
    shards = []
    for lo, hi in dom:
        a = lo
        while a <= hi:
            b = min(a + size - 1, hi)
            shards.append((a, b))
            a = b + 1
    spec = {"kind": kind, "domain": dom, "shard_log2": shard_log2, "tool": tool_digest(kind)}
    sid = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    return {"spec": spec, "spec_id": sid, "shards": shards}


def run_shard(kind: str, spec_id: str, lo: int, hi: int) -> dict:
    bits = np.arange(lo, hi + 1, dtype=np.uint64).astype(np.uint32)
    t = bits.view(np.float32)
    v = values(kind, t)
    r, i = R.check_f32(t, v)
    return {"spec_id": spec_id, "lo": lo, "hi": hi, "inputs": int(t.size), "max_rel_error": r,
            "at_bits": int(bits[i]), "value_bits": int(v[i:i + 1].view(np.uint32)[0])}


def _path(work: Path, spec_id: str, lo: int) -> Path:
    return work / spec_id / f"{lo:08x}.json"


def _valid(rec: dict | None, spec_id: str, lo: int, hi: int) -> bool:
    return (isinstance(rec, dict) and rec.get("spec_id") == spec_id and rec.get("lo") == lo and rec.get("hi") == hi
            and rec.get("inputs") == hi - lo + 1 and isinstance(rec.get("max_rel_error"), float)
            and lo <= rec.get("at_bits", -1) <= hi)


def _read(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _write_atomic(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".part-")
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f, sort_keys=True)
    os.replace(tmp, p)


def _job(args):
    kind, spec_id, lo, hi, work, fail_at = args
    if fail_at is not None and lo == fail_at:
        raise RuntimeError(f"INJECTED_INTERRUPT:{lo:08x}")
    rec = run_shard(kind, spec_id, lo, hi)
    _write_atomic(_path(Path(work), spec_id, lo), rec)
    return lo


def execute(kind: str, work: Path, dom: list[tuple[int, int]], shard_log2: int = 22, workers: int = 2,
            fail_at: int | None = None) -> dict:
    """Run missing/invalid shards (resume), then merge. fail_at simulates an interruption (tests)."""
    pl = plan(kind, dom, shard_log2)
    todo = [(a, b) for a, b in pl["shards"] if not _valid(_read(_path(work, pl["spec_id"], a)), pl["spec_id"], a, b)]
    args = [(kind, pl["spec_id"], a, b, str(work), fail_at) for a, b in todo]
    if workers <= 1:
        for x in args:
            _job(x)
    else:
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_job, args))
    return merge(kind, work, dom, shard_log2) | {"recomputed_shards": len(todo)}


def coverage(dom: list[tuple[int, int]], shards: list[tuple[int, int]]) -> tuple[bool, str]:
    """Shards must tile every domain interval exactly: no gap, no overlap, nothing outside."""
    s = sorted(shards)
    for a, b in s:
        if a > b:
            return False, f"EMPTY_SHARD:{a:08x}"
    for (a1, b1), (a2, b2) in zip(s, s[1:]):
        if a2 <= b1:
            return False, f"OVERLAP:{a1:08x}-{b1:08x}/{a2:08x}"
    for lo, hi in sorted(dom):
        inside = [(a, b) for a, b in s if lo <= a <= hi or lo <= b <= hi]
        if not inside or inside[0][0] != lo or inside[-1][1] != hi:
            return False, f"GAP_AT_EDGE:{lo:08x}-{hi:08x}"
        for (a1, b1), (a2, b2) in zip(inside, inside[1:]):
            if a2 != b1 + 1:
                return False, f"GAP:{b1:08x}-{a2:08x}"
    outside = [(a, b) for a, b in s if not any(lo <= a and b <= hi for lo, hi in dom)]
    if outside:
        return False, f"OUTSIDE:{outside[0][0]:08x}"
    return True, "OK"


def merge(kind: str, work: Path, dom: list[tuple[int, int]], shard_log2: int) -> dict:
    pl = plan(kind, dom, shard_log2)
    recs, bad = [], []
    for a, b in pl["shards"]:
        p = _path(work, pl["spec_id"], a)
        r = _read(p)
        if not _valid(r, pl["spec_id"], a, b):
            bad.append(f"{a:08x}")
            continue
        recs.append(r | {"file_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    expected = sum(hi - lo + 1 for lo, hi in dom)
    if bad:
        return {"status": "INCOMPLETE", "missing_or_invalid": bad[:20], "missing_count": len(bad), "spec": pl["spec"]}
    ok, why = coverage(dom, [(r["lo"], r["hi"]) for r in recs])
    n = sum(r["inputs"] for r in recs)
    if not ok or n != expected:
        return {"status": "COVERAGE_FAIL", "reason": why if not ok else f"COUNT:{n}!={expected}", "spec": pl["spec"]}
    best = max(recs, key=lambda r: r["max_rel_error"])
    return {"status": "COMPLETE", "kind": kind, "spec": pl["spec"], "spec_id": pl["spec_id"], "shards": len(recs),
            "inputs": n, "max_rel_error": best["max_rel_error"],
            "at": float(np.array([best["at_bits"]], np.uint32).view(np.float32)[0]),
            "worst_shard": f"{best['lo']:08x}",
            "shard_digest": hashlib.sha256("".join(r["file_sha256"] for r in recs).encode()).hexdigest()}


def recheck_shard_worst(rec: dict, digits: int = 50) -> dict:
    """Independent check of a shard's reported worst point with mpmath (no enclosure code involved)."""
    import mpmath as mp
    t = float(np.array([rec["at_bits"]], np.uint32).view(np.float32)[0])
    v = float(np.array([rec["value_bits"]], np.uint32).view(np.float32)[0])
    with mp.workdps(digits):
        e = mp.exp(mp.mpf(t))
        true = abs(mp.mpf(v) - e) / e
        gap = mp.mpf(rec["max_rel_error"]) - true
        return {"true_rel_error": float(true), "reported": rec["max_rel_error"], "gap": float(gap),
                "ok": bool(gap >= 0 and gap <= mp.mpf(2) ** -40)}


if __name__ == "__main__":
    kind, work = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    limit = float(sys.argv[4]) if len(sys.argv) > 4 else 64.0
    log2 = int(sys.argv[5]) if len(sys.argv) > 5 else 22
    print(json.dumps(execute(kind, work, domain(limit), log2, workers), indent=1))
