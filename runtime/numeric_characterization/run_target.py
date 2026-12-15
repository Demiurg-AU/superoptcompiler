"""C-08: build and run the TARGET expf characterization (expf_rel_target.c) for a cross triple under qemu-user.

    python3 -m runtime.numeric_characterization.run_target aarch64-linux-gnu [--from-dir DIR]

rho_target is a rigorous bound GIVEN assumption A-EXP64:
    w   = max over every binary32 t in [-4, 0] of |expf(t) - exp_d(t)| / exp_d(t)   (exhaustive, on the target)
    A-EXP64: |exp_d(t) - exp(t)| <= eps * exp(t), eps = 2^-52          (glibc exp(double) accuracy claim)
    => |expf(t) - exp(t)| / exp(t) <= w (1 + eps) + eps                 (exact rational arithmetic)
A-EXP64 is cross-checked against the host's long-double exp on every 1024-th input (recorded, PLAUSIBLE_UNVERIFIED).
The emulator is part of the conditions: an emulated result is never presented as native."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from runtime.numeric_characterization import DATA, target_conditions, target_key

HERE = Path(__file__).resolve().parent
EPS_EXP64 = Fraction(1, 2 ** 52)


def _build(triple: str, work: Path) -> Path:
    exe = work / f"expf_rel_target-{triple}"
    subprocess.run([f"{triple}-gcc", "-O2", "-static", "-ffp-contract=off", str(HERE / "expf_rel_target.c"),
                    "-o", str(exe), "-lm"], check=True)
    return exe


def characterize(triple: str, work: Path, from_dir: Path | None = None) -> dict:
    cond = target_conditions(triple)
    if cond is None:
        raise RuntimeError(f"SYSROOT_MISSING:{triple}")
    work.mkdir(parents=True, exist_ok=True)
    exe = _build(triple, work)
    qemu = shutil.which(f"qemu-{triple.split('-')[0]}")
    if not qemu:
        raise RuntimeError(f"QEMU_MISSING:{triple}")
    if from_dir:                                   # outputs of the same executable run earlier (sha256 checked)
        mx = json.loads((from_dir / "max.json").read_text())
        samp = (from_dir / "sample.bin").read_bytes()
        if json.loads((from_dir / "exe.json").read_text())["sha256"] != hashlib.sha256(exe.read_bytes()).hexdigest():
            raise RuntimeError("PRECOMPUTED_OUTPUT_FROM_A_DIFFERENT_EXECUTABLE")
    else:
        mx = json.loads(subprocess.run([qemu, str(exe), "max", "-4", "0"], capture_output=True, text=True, check=True).stdout)
        samp = subprocess.run([qemu, str(exe), "sample", "-4", "0", "1024"], capture_output=True, check=True).stdout
    rec = np.frombuffer(samp, dtype=np.dtype([("t", "<f4"), ("e", "<f8")]))
    t = rec["t"].astype(np.longdouble)
    ref = np.exp(t)                                # host long double (x87 80-bit on x86-64)
    rel = np.abs(rec["e"].astype(np.longdouble) - ref) / ref
    w = Fraction(repr(float(mx["max_rel_error_vs_exp_double"])))
    rho = w * (1 + EPS_EXP64) + EPS_EXP64
    out = {"kind": "expf_rel", "triple": triple, "domain": [-4.0, 0.0], "inputs": mx["inputs"],
           "max_rel_error_vs_exp_double": mx["max_rel_error_vs_exp_double"], "at": mx["at"],
           "max_rel_error": float(rho) * (1 + 1e-15),
           "derivation": "rho = w(1+eps)+eps, eps = 2^-52 (A-EXP64), exact rationals, rounded up",
           "assumption_A_EXP64": {"statement": "target exp(double) relative error <= 2^-52 on [-4, 0]",
                                  "type": "ASSUMPTION", "status": "PLAUSIBLE_UNVERIFIED",
                                  "sample_check": {"samples": int(rec.size), "step": 1024,
                                                   "max_rel_vs_host_longdouble": float(rel.max()),
                                                   "within_eps": bool(rel.max() <= float(EPS_EXP64))}},
           "execution": "QEMU_EMULATED (not native)",
           "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
           "conditions": cond}
    f = DATA / f"expf_rel-target-{triple}-{target_key(cond)}.json"
    f.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    tr = sys.argv[1]
    fd = Path(sys.argv[sys.argv.index("--from-dir") + 1]) if "--from-dir" in sys.argv else None
    print(json.dumps(characterize(tr, Path("/tmp/superopt-target-char") / tr, fd), indent=1))
