"""PORT-01 evidence: native, emulated (QEMU) and SIGILL-control witnesses.

Writes evidence/portability/PORT-01/*.json. Every check records the environment
type (NATIVE / EMULATED / SYNTHETIC) and whether the environment actually showed
the profile it was supposed to show (PORT-R10). Missing tools -> NOT_TESTED.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "evidence" / "portability" / "PORT-01"

from runtime.hw import discovery as D  # noqa: E402
from runtime.hw.dispatch import eligible  # noqa: E402
from runtime.hw.registry import AVX2_SET, AVX512_SET, REGISTRY, KernelSpec  # noqa: E402
from runtime.hw.contracts import Contract  # noqa: E402

AVX2_KERNEL = r"""
#include <immintrin.h>
#include <stdio.h>
int main(void){ volatile int x=3; __m256i a=_mm256_set1_epi32(x), b=_mm256_add_epi32(a,a);
  int o[8]; _mm256_storeu_si256((__m256i*)o,b); printf("%d\n",o[0]); return 0; }
"""
AVX512_KERNEL = r"""
#include <immintrin.h>
#include <stdio.h>
int main(void){ volatile int x=3; __m512i a=_mm512_set1_epi32(x), b=_mm512_add_epi32(a,a);
  int o[16]; _mm512_storeu_si512(o,b); printf("%d\n",o[0]); return 0; }
"""
ARM_HWCAP = r"""
#include <stdio.h>
#include <sys/auxv.h>
int main(void){ printf("{\"hwcap\":%lu,\"hwcap2\":%lu}\n", getauxval(AT_HWCAP), getauxval(AT_HWCAP2)); return 0; }
"""

# (qemu cpu model, expected levels the emulator must show for the test to be valid)
QEMU_X86 = [("qemu64", {"avx2": False, "avx512f": False}),
            ("Westmere", {"avx2": False, "avx512f": False}),
            ("Haswell", {"avx2": True, "avx512f": False}),
            ("Skylake-Server", {"avx2": True, "avx512f": True}),
            ("SapphireRapids", {"avx2": True, "avx512f": True, "amx_tile": True})]


def _cc(src: str, out: Path, flags: list[str], cc: str = "gcc") -> bool:
    c = out.with_suffix(".c")
    c.write_text(src)
    return subprocess.run([cc, *flags, str(c), "-o", str(out)], capture_output=True).returncode == 0


def _run(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    sig = -p.returncode if p.returncode < 0 else (p.returncode - 128 if p.returncode > 128 else None)
    return {"cmd": cmd[-3:], "rc": p.returncode, "signal": sig,
            "sigill": sig == 4, "stdout": p.stdout.strip()[:120]}


def _dispatch_table(h: D.HardwareProfile) -> list[dict]:
    return [eligible(k, h, None).to_json() for k in REGISTRY.values()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT,
                    help="evidence directory; use a NEW directory for re-runs so committed "
                         "evidence and its SHA256SUMS are not overwritten")
    ap.add_argument("--env-label", required=True,
                    help='e.g. "NATIVE (owner Tiger Lake, WSL2)"')
    ap.add_argument("--overwrite-committed", action="store_true")
    args = ap.parse_args()
    out = args.out
    if out.resolve() == OUT.resolve() and (OUT / "SHA256SUMS").exists() and not args.overwrite_committed:
        sys.exit("refusing to overwrite committed PORT-01 evidence; pass --out <new dir>")
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="port01-"))
    qemu = shutil.which("qemu-x86_64")
    qemu_a64 = shutil.which("qemu-aarch64")
    cross = shutil.which("aarch64-linux-gnu-gcc")
    exe, obj = D.build_probe(tmp / "probe")

    # ---------------- native
    native = D.discover()
    child = subprocess.run([sys.executable, "-c",
        "import json,sys; sys.path.insert(0, %r)\n"
        "from runtime.hw import discovery as D\n"
        "b=D.amx_permission_state(); r=D.request_amx_permission(); a=D.amx_permission_state()\n"
        "p=D.discover(); print(json.dumps({'before':b,'request':r,'after':a,"
        "'amx_tile_usable':'amx_tile' in p.os_enabled}))" % str(ROOT)],
        capture_output=True, text=True)
    amx = json.loads(child.stdout) if child.returncode == 0 else {"error": child.stderr[-300:]}
    native_doc = {
        "environment": args.env_label,
        "profile": native.to_json(),
        "reconciliation_with_proc_cpuinfo": D.reconcile_with_cpuinfo(native),
        "reconciliation_note": "/proc/cpuinfo lists AMX as a CPU capability; CPUID+XCR0+per-process "
                               "permission is the usable view, so a difference limited to amx_* "
                               "before arch_prctl is expected",
        "amx_permission_child_process": amx,
        "dispatch": _dispatch_table(native),
    }

    # ---------------- emulated x86 (QEMU user mode)
    emu, sig = [], []
    k2, k5 = tmp / "k_avx2", tmp / "k_avx512"
    built2 = _cc(AVX2_KERNEL, k2, ["-O0", "-mavx2"])
    built5 = _cc(AVX512_KERNEL, k5, ["-O0", "-mavx512f"])
    # the control is only meaningful if the binaries really contain the extension
    def _uses(binary: Path, reg: str) -> int:
        out = subprocess.run(["objdump", "-d", str(binary)], capture_output=True, text=True).stdout
        return out.count("%" + reg)
    kernel_isa_witness = {"k_avx2_ymm_refs": _uses(k2, "ymm") if built2 else None,
                          "k_avx512_zmm_refs": _uses(k5, "zmm") if built5 else None}
    avx2_kernel = KernelSpec("probe_avx2_kernel", "x86_64", AVX2_SET, Contract("UNVERIFIED"), True)
    avx512_kernel = KernelSpec("probe_avx512_kernel", "x86_64", AVX512_SET, Contract("UNVERIFIED"), True)
    for cpu, expect in QEMU_X86:
        if not qemu:
            emu.append({"qemu_cpu": cpu, "status": "NOT_TESTED", "why": "qemu-x86_64 missing"})
            continue
        runner = [qemu, "-cpu", cpu]
        try:
            h = D.discover(runner=runner)
        except RuntimeError as e:   # the probe itself must never SIGILL
            emu.append({"qemu_cpu": cpu, "status": "FAIL", "why": str(e)[:200]})
            continue
        seen = {f: (f in h.os_enabled or f in h.cpu_features) for f in expect}
        valid = seen == expect
        rec = {"qemu_cpu": cpu, "expected": expect, "detected": seen,
               "test_valid": valid, "status": "PASS" if valid else "INVALID_ENVIRONMENT",
               "why": None if valid else "emulator does not provide the requested ISA; "
                                         "profile NOT_TESTED via QEMU",
               "profile": h.to_json(), "dispatch": _dispatch_table(h)}
        emu.append(rec)
        if not valid:
            continue
        # SIGILL control (PORT-R10): run each test kernel unguarded and guarded.
        for spec, binary, built in ((avx2_kernel, k2, built2), (avx512_kernel, k5, built5)):
            if not built:
                continue
            d = eligible(spec, h, None)
            unguarded = _run([*runner, str(binary)])
            guarded = {"executed": False, "refused_with": list(d.reasons)} if not d.eligible \
                else {"executed": True, **_run([*runner, str(binary)])}
            sig.append({"qemu_cpu": cpu, "kernel": spec.name, "eligible": d.eligible,
                        "unguarded_run": unguarded, "guarded_run": guarded,
                        "consistent": (d.eligible and not unguarded["sigill"])
                                      or (not d.eligible and unguarded["sigill"])})

    # probe below AVX2: must not SIGILL (PORT-R12)
    below = [e for e in emu if e.get("qemu_cpu") in ("qemu64", "Westmere")]
    probe_safe = {"status": "PASS" if below and all(e["status"] == "PASS" for e in below) else
                  ("NOT_TESTED" if not qemu else "FAIL"),
                  "profiles": [e["qemu_cpu"] for e in below]}

    # ---------------- ARM64 (QEMU user mode, static binary)
    arm = []
    if qemu_a64 and cross:
        a = tmp / "hwcap_a64"
        if _cc(ARM_HWCAP, a, ["-O1", "-static"], cc=cross):
            for cpu in ("cortex-a53", "neoverse-n1", "max"):
                r = _run([qemu_a64, "-cpu", cpu, str(a)])
                try:
                    vals = json.loads(r["stdout"])
                    h = D.decode_arm64(vals["hwcap"], vals["hwcap2"], source="EMULATED")
                    arm.append({"qemu_cpu": cpu, "status": "PASS", "profile": h.to_json(),
                                "neon_generic_isa_ok": {"fp", "asimd"} <= h.os_enabled,
                                "dispatch": _dispatch_table(h)})
                except (ValueError, KeyError):
                    arm.append({"qemu_cpu": cpu, "status": "FAIL", "run": r})
    else:
        arm.append({"status": "NOT_TESTED", "why": "qemu-aarch64 or aarch64 cross compiler missing"})

    invalid_emu = [e["qemu_cpu"] for e in emu if e.get("status") == "INVALID_ENVIRONMENT"]
    not_tested = [
        {"item": "Intel SDE profiles (AVX-512 without AMX, AVX-512+AMX emulated)", "status": "NOT_TESTED",
         "why": "PORT-R11: SDE only in a disposable CI VM or isolated environment, never on a workstation"},
        {"item": "native ARM64", "status": "NOT_TESTED", "why": "PORT-08 (ubuntu-24.04-arm runner)"},
    ]
    if not qemu:
        not_tested.append({"item": "all QEMU x86 profiles", "status": "NOT_TESTED", "why": "qemu-x86_64 missing"})
    if invalid_emu:
        not_tested.append({"item": "QEMU profiles " + ", ".join(invalid_emu), "status": "NOT_TESTED",
                           "why": "emulator did not expose the requested ISA (test marked INVALID_ENVIRONMENT)"})
    if not (qemu_a64 and cross):
        not_tested.append({"item": "ARM64 under QEMU", "status": "NOT_TESTED",
                           "why": "qemu-aarch64 or aarch64-linux-gnu-gcc missing"})

    docs = {
        "native-evidence.json": native_doc,
        "emulation-evidence.json": {"x86_qemu": emu, "probe_below_avx2": probe_safe, "arm64_qemu": arm},
        "negative-tests.json": {"kernel_isa_witness": kernel_isa_witness, "sigill_control": sig,
                                "all_consistent": bool(sig) and all(s["consistent"] for s in sig),
                                "note": "eligible=false must coincide with a real SIGILL when run "
                                        "unguarded; the guarded path never executes it"},
        "hardware-profiles.json": {"native": native.to_json(),
                                   "emulated": [e.get("profile") for e in emu if e.get("profile")],
                                   "arm64_emulated": [a.get("profile") for a in arm if a.get("profile")]},
        "not-tested.json": not_tested,
    }
    for name, doc in docs.items():
        (out / name).write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({"native_amx": amx, "emu": [(e["qemu_cpu"], e["status"]) for e in emu if "qemu_cpu" in e],
                      "probe_below_avx2": probe_safe["status"],
                      "sigill_consistent": docs["negative-tests.json"]["all_consistent"],
                      "sigill": [(s["qemu_cpu"], s["kernel"], s["eligible"], s["unguarded_run"]["sigill"]) for s in sig],
                      "arm": [(a.get("qemu_cpu"), a["status"]) for a in arm]}, indent=1))


if __name__ == "__main__":
    main()
