"""AUD-P3-11: reproducible preparation of the release components BEFORE the machine manifest is measured.

    python3 scripts/portability/prepare_assets.py OUT_DIR [--alive2-src DIR] [--llvm21-prefix DIR]

Components (every consumer of them: runtime/build_info._asset_requests -> verify_assets / scalar_session,
runtime/dispatch.select_backend, runtime/toolchain_contract (alive-tv), verifier/ir_translation_validator):
  toolchain/alive-tv                               Alive2 v21.0 (913e1556) built from the pinned source with LLVM 21
  engine/egraph/target/release/superopt-egraph     cargo build --release --locked (engine/egraph/Cargo.lock)
  runtime/assets/llvm_baseline/kernel.so           compile_program(<fixed expression>, vector, baseline) + 8 native checks
  runtime/assets/dispatch-policy.json              policy bound to the baseline digest, no performance claim

Rules: nothing is skipped or faked. A component that already exists is never overwritten: it is rebuilt in OUT_DIR
and must be byte-identical (REPRODUCED) or the run stops with ASSET_EXISTS_DIFFERENT. New components are written
atomically (temporary name, then rename). DISTRIBUTION*.json are NOT written here: the manifest is measured
afterwards by scripts/portability/make_distribution_manifest.py, which then records these digests.
Result: OUT_DIR/asset-preparation.json (+ build logs); exit 0 only if all four are PRESENT and verified."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ALIVE_REV = "913e1556032ee70a9ebf147b5a0c7e10086b7490"
ALIVE_TAG = "v21.0"
EXPRESSION = "x*y+x*z-(y+z)*(x-1)"          # unchanged from scripts/build_assets_v0183.py (dispatch ABI)
CHECK_SIZES = (0, 1, 7, 8, 17, 33, 1024, 10009)
SEED = 20261204

DEST = {"alive-tv": ROOT / "toolchain/alive-tv",
        "egraph": ROOT / "engine/egraph/target/release/superopt-egraph",
        "baseline": ROOT / "runtime/assets/llvm_baseline/kernel.so",
        "policy": ROOT / "runtime/assets/dispatch-policy.json"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _run(cmd, log: Path, **kw):
    with open(log, "ab") as f:
        f.write(("$ " + " ".join(map(str, cmd)) + "\n").encode())
        r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise RuntimeError(f"STEP_FAILED:{cmd[0]}:rc={r.returncode} (see {log.name})")


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def place(name: str, built: Path, mode: int) -> dict:
    """Install `built` at DEST[name] unless something is there; an existing file must equal the rebuild."""
    dest, digest = DEST[name], sha(built)
    if dest.exists():
        have = sha(dest)
        if have != digest:
            raise RuntimeError(f"ASSET_EXISTS_DIFFERENT:{name}:have={have}:rebuilt={digest}")
        return {"status": "REPRODUCED", "sha256": digest, "path": _rel(dest)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    shutil.copy2(built, tmp)
    os.chmod(tmp, mode)
    os.replace(tmp, dest)
    return {"status": "CREATED", "sha256": digest, "path": _rel(dest)}


def alive_smoke(exe: Path, d: Path) -> dict:
    """A correct pair must verify and a wrong pair must be reported incorrect (by the summary, not the exit code:
    Alive2 exits 0 on a detected mismatch - AUD-P3-02)."""
    from verifier.alive_gate import parse_summary
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.ll").write_text("define i32 @f(i32 %x) {\n  %y = add i32 %x, %x\n  ret i32 %y\n}\n")
    (d / "b.ll").write_text("define i32 @f(i32 %x) {\n  %y = shl i32 %x, 1\n  ret i32 %y\n}\n")
    (d / "c.ll").write_text("define i32 @f(i32 %x) {\n  %y = shl i32 %x, 2\n  ret i32 %y\n}\n")
    ok = subprocess.run([str(exe), str(d / "a.ll"), str(d / "b.ll")], capture_output=True, text=True)
    bad = subprocess.run([str(exe), str(d / "a.ll"), str(d / "c.ll")], capture_output=True, text=True)
    g = parse_summary(ok.stdout + ok.stderr, ok.returncode)
    w = parse_summary(bad.stdout + bad.stderr, bad.returncode)
    return {"correct_pair": "PASS" if g["verdict"] == "PASS" else f"FAIL:{g['reason']}",
            "wrong_pair_detected": "PASS" if w["verdict"] == "FAIL" else f"FAIL:{w['reason']}",
            "wrong_pair_exit_code": bad.returncode}


def alive2(out: Path, src: Path | None, prefix: Path | None) -> dict:
    log = out / "alive2-build.log"
    if src is None:
        src = out / "alive2-src"
        if not src.exists():
            _run(["git", "clone", "-q", "https://github.com/AliveToolkit/alive2", src], log)
    _run(["git", "-C", src, "checkout", "-q", "--detach", ALIVE_REV], log)
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", src, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    tag = subprocess.run(["git", "-C", src, "describe", "--tags", "--always"], capture_output=True, text=True).stdout.strip()
    if head != ALIVE_REV or dirty or tag != ALIVE_TAG:
        raise RuntimeError(f"ALIVE2_SOURCE_NOT_PINNED:{head}:{tag}:{'dirty' if dirty else 'clean'}")
    prefix = prefix or Path("/usr/lib/llvm-21")
    cc, cxx = shutil.which("clang-21"), shutil.which("clang++-21")
    if not (cc and cxx and (prefix / "lib/cmake/llvm").is_dir()):
        raise RuntimeError(f"LLVM21_DEVELOPMENT_MISSING:{prefix}")
    b = out / "alive2-build"
    _run(["cmake", "-S", src, "-B", b, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_C_COMPILER={cc}",
          f"-DCMAKE_CXX_COMPILER={cxx}", f"-DLLVM_DIR={prefix}/lib/cmake/llvm", f"-DCMAKE_PREFIX_PATH={prefix}",
          f"-DCMAKE_C_FLAGS=-ffile-prefix-map={out}=/superopt-build",
          f"-DCMAKE_CXX_FLAGS=-ffile-prefix-map={out}=/superopt-build", "-DBUILD_TV=ON",
          *os.environ.get("SUPEROPT_ALIVE2_CMAKE_EXTRA", "").split()], log)
    _run(["cmake", "--build", b, "--target", "alive-tv", "--parallel", os.environ.get("SUPEROPT_JOBS", "2")], log)
    exe = b / "alive-tv"
    sm = alive_smoke(exe, out / "alive-smoke")
    if not (sm["correct_pair"] == "PASS" and sm["wrong_pair_detected"] == "PASS"):
        raise RuntimeError(f"ALIVE2_SMOKE_FAILED:{sm}")
    r = place("alive-tv", exe, 0o755)
    return r | {"source": {"revision": head, "tag": tag}, "llvm_prefix": str(prefix),
                "compilers": {"clang-21": {"path": cc, "sha256": sha(Path(os.path.realpath(cc)))}},
                "smoke": sm}


def egraph(out: Path) -> dict:
    log = out / "egraph-build.log"
    tgt = out / "cargo-target"
    env = {**os.environ, "CARGO_TARGET_DIR": str(tgt),
           "RUSTFLAGS": f"--remap-path-prefix={out}=/superopt-build --remap-path-prefix={ROOT}=/superopt-src"}
    lock = ROOT / "engine/egraph/Cargo.lock"
    before = sha(lock)
    _run(["cargo", "build", "--manifest-path", ROOT / "engine/egraph/Cargo.toml", "--release", "--locked"], log, env=env)
    if sha(lock) != before:
        raise RuntimeError("CARGO_LOCK_CHANGED")
    return place("egraph", tgt / "release/superopt-egraph", 0o755) | {"cargo_lock_sha256": before}


def baseline_and_policy(out: Path) -> dict:
    import numpy as np

    from frontend.vector_i32 import prepare
    from runtime.build_info import digest
    from runtime.compiler import compile_program
    report = compile_program(EXPRESSION, ("x", "y", "z"), out / "dispatch-build", "vector", "baseline")
    if report.get("verdict") != "PASS_CODEGEN" or report.get("selected") != "baseline":
        raise RuntimeError(f"BASELINE_BUILD_FAILED:{report.get('verdict')}:{report.get('error', '')[:200]}")
    so = Path(report["native_binary"])
    if digest(so) != report["native_sha256"]:
        raise RuntimeError("BASELINE_DIGEST_MISMATCH")
    rng = np.random.default_rng(SEED)
    checks = []
    for n in CHECK_SIZES:                           # x*y + x*z - (y+z)(x-1) == y + z  (mod 2^32)
        x, y, z = [rng.integers(0, 2 ** 32, n, dtype=np.uint32) for _ in range(3)]
        o = np.empty_like(x)
        prepare(so, (x, y, z), o)()
        ok = bool(np.array_equal(o, y + z))
        checks.append({"n": n, "result": "PASS" if ok else "FAIL"})
        if not ok:
            raise RuntimeError(f"BASELINE_NATIVE_CHECK_FAILED:n={n}")
    b = place("baseline", so, 0o644)
    pol = {"scope": "polynomial_i32_v013", "default_backend": "llvm_baseline", "default_binary_sha256": b["sha256"],
           "entries": [], "performance_claim": "NOT_MEASURED_FOR_NEW_BUILD"}
    pf = out / "dispatch-policy.json"
    pf.write_text(json.dumps(pol, sort_keys=True, indent=2) + "\n")
    p = place("policy", pf, 0o644)
    return {"baseline": b | {"expression": EXPRESSION, "native_checks": checks,
                             "toolchain_contract": report.get("toolchain_contract")}, "policy": p}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--alive2-src", type=Path)
    ap.add_argument("--llvm21-prefix", type=Path)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "components": {}}
    rc = 0
    for name, fn in (("alive-tv", lambda: alive2(out, a.alive2_src, a.llvm21_prefix)),   # alive-tv first: proofs need it
                     ("egraph", lambda: egraph(out)), ("baseline+policy", lambda: baseline_and_policy(out))):
        try:
            res["components"][name] = fn()
        except Exception as e:                       # noqa: BLE001
            res["components"][name] = {"status": "FAILED", "error": f"{type(e).__name__}:{str(e)[:400]}"}
            rc = 1
            break                                    # later components depend on earlier ones
    res["assets"] = {k: ({"status": "PRESENT", "sha256": sha(p)} if p.is_file() else {"status": "ABSENT"})
                     for k, p in DEST.items()}
    res["verdict"] = "ASSETS_READY" if rc == 0 and all(v["status"] == "PRESENT" for v in res["assets"].values()) else "HOLD"
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "asset-preparation.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"verdict": res["verdict"], "assets": res["assets"]}, indent=1))
    return 0 if res["verdict"] == "ASSETS_READY" else 1


if __name__ == "__main__":
    sys.exit(main())
