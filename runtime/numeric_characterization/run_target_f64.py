"""C22-NR: TARGET characterization of exp(double) on [-4, 0] for a cross triple, run under qemu-user with the target
sysroot libm (never the host libm).

    python3 -m runtime.numeric_characterization.run_target_f64 aarch64-linux-gnu

What it is: a deterministic SAMPLE (every k/1024 plus 131072 pseudo-random binary64 inputs), each target result
compared with a rigorous interval enclosure of exp(t) (mpmath.iv, prec 200). The maximum is an observed value, not
a proof: it is used only to FALSIFY assumption A-EXP64 (relative error <= 2^-52) on this target; the binary64
softmax bound stays BOUND_CONDITIONAL:A-EXP64. Keyed by the target conditions (libm.a sha256, cross gcc, qemu)."""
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
SAMPLES = 131072
A_EXP64 = Fraction(1, 2 ** 52)


def _fr(t):
    sign, man, ex, _ = t
    v = Fraction(man) * (Fraction(2) ** ex)
    return -v if sign else v


def characterize(triple: str, work: Path) -> dict:
    import mpmath
    cond = target_conditions(triple)
    if cond is None:
        raise RuntimeError(f"SYSROOT_MISSING:{triple}")
    work.mkdir(parents=True, exist_ok=True)
    exe = work / f"exp_rel_f64_target-{triple}"
    subprocess.run([f"{triple}-gcc", "-O2", "-static", "-ffp-contract=off", str(HERE / "exp_rel_f64_target.c"),
                    "-o", str(exe), "-lm"], check=True)
    qemu = shutil.which(f"qemu-{triple.split('-')[0]}")
    if not qemu:
        raise RuntimeError(f"QEMU_MISSING:{triple}")
    raw = subprocess.run([qemu, str(exe), str(SAMPLES)], capture_output=True, check=True).stdout
    rec = np.frombuffer(raw, dtype=np.dtype([("t", "<f8"), ("e", "<f8")]))
    iv = mpmath.iv
    iv.prec = 200
    worst, at, worst_ulp = Fraction(0), 0.0, 0.0
    for t, e in zip(rec["t"].tolist(), rec["e"].tolist()):
        ft = Fraction(t)
        enc = iv.exp(iv.mpf(ft.numerator) / iv.mpf(ft.denominator))
        lo, hi = _fr(enc._mpi_[0]), _fr(enc._mpi_[1])
        fe = Fraction(e)
        rel = max(abs(fe - lo), abs(fe - hi)) / lo          # upper bound of |e - exp(t)| / exp(t)
        if rel > worst:
            worst, at = rel, t
            worst_ulp = float(abs(fe - (lo + hi) / 2) / Fraction(np.spacing(e)))
    out = {"kind": "exp_rel_f64", "triple": triple, "domain": [-4.0, 0.0], "inputs": int(rec.size),
           "sample": f"every k/1024 (k=0..4096) + {SAMPLES} xorshift64 binary64 inputs in [-4,0)",
           "max_rel_error_upper": float(worst) * (1 + 1e-15), "at": at, "max_ulp_observed": worst_ulp,
           "reference": "mpmath.iv exp, prec 200 (rigorous enclosure; the upper end of the error is recorded)",
           "assumption_A_EXP64": {"statement": "target exp(double) relative error <= 2^-52 on [-4, 0]", "type": "ASSUMPTION",
                                  "status": "PLAUSIBLE_UNVERIFIED",
                                  "falsification_sample": "NO_COUNTEREXAMPLE" if worst <= A_EXP64 else "FALSIFIED"},
           "execution": "QEMU_EMULATED (not native)", "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
           "conditions": cond}
    f = DATA / f"exp_rel_f64-target-{triple}-{target_key(cond)}.json"
    f.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(characterize(sys.argv[1], Path("/tmp/superopt-target-char-f64") / sys.argv[1]), indent=1))
