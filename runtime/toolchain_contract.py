"""Stage 04: Universal Toolchain Contract (G03, G04, G07, G08)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from runtime.build_info import VERSION, digest

ROOT = Path(__file__).resolve().parents[1]

STATUS_VERIFIED = "VERIFIED"
STATUS_DRIFT = "TOOLCHAIN_DRIFT"
STATUS_MISSING = "ENV_MISSING"
STATUS_DEFECT = "COMPILER_DEFECT"

# S07-F06: certification modes (INT, integration/port02e)
MODE_EXACT = "EXACT_REPRODUCTION"
MODE_COMPAT = "VERIFIED_COMPATIBILITY"
MODE_RESEARCH = "RESEARCH"
MODES = (MODE_EXACT, MODE_COMPAT, MODE_RESEARCH)
FIT, UNFIT, FIT_NOT_TESTED = "FIT", "UNFIT", "NOT_TESTED"


def toolchain_mode() -> str:
    """The certification mode in force: SUPEROPT_TOOLCHAIN_MODE, default VERIFIED_COMPATIBILITY."""
    m = os.environ.get("SUPEROPT_TOOLCHAIN_MODE", MODE_COMPAT)
    if m not in MODES:
        raise ValueError(f"UNKNOWN_TOOLCHAIN_MODE:{m}")
    return m


@dataclass(frozen=True)
class ToolProbeResult:
    name: str
    family: str
    status: str
    reason: str
    resolved_path: str | None = None
    version_banner: str | None = None
    sha256: str | None = None
    manifest_expected_sha256: str | None = None
    self_test_passed: bool = False
    identity: str | None = None            # MATCH | MISMATCH | NO_MANIFEST_ENTRY (S07-F06)
    fitness: dict | None = None            # {"status": FIT|UNFIT|NOT_TESTED, "checks": {...}} (TC-01)
    rejected: list | None = None           # unfit candidates tried before this one (TC-01)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _home() -> Path:
    return Path(os.environ.get("HOME") or Path.home())


def _candidate_search_dirs(root: Path) -> list[Path]:
    dirs: list[Path] = []
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p:
            dirs.append(Path(p))
    home = _home()
    extra = [
        root / "toolchain",
        Path("/usr/lib/llvm-22/bin"),
        Path("/usr/lib/llvm-21/bin"),
        home / ".elan" / "bin",
        home / ".cargo" / "bin",
    ]
    # INT ACCEPT follow-up: versioned LLVM installs (Ubuntu puts llvm-objdump/llc only there, without a suffix)
    import glob as _glob
    for d in sorted(_glob.glob("/usr/lib/llvm-*/bin"), key=lambda x: int(re.sub(r"\D", "", x) or 0), reverse=True):
        extra.append(Path(d))
    opt_root = home / "opt"
    if opt_root.is_dir():
        for d in sorted(opt_root.glob("superoptcompiler-*"), reverse=True):
            tc = d / "toolchain"
            if tc.is_dir():
                extra.append(tc)
    for d in extra:
        if d not in dirs:
            dirs.append(d)
    return dirs


def resolve_executable(
    candidates: tuple[str, ...],
    *,
    env_var: str | None = None,
    root: Path = ROOT,
    search_dirs: list[Path] | None = None,
) -> Path | None:
    if env_var and os.environ.get(env_var):
        explicit = Path(os.environ[env_var]).expanduser()
        return explicit if explicit.is_file() and os.access(explicit, os.X_OK) else None
    dirs = search_dirs if search_dirs is not None else _candidate_search_dirs(root)
    for cand in candidates:
        cpath = Path(cand)
        if cpath.is_absolute():
            if cpath.is_file() and os.access(cpath, os.X_OK):
                return cpath
            continue
        for d in dirs:
            full = d / cand
            if full.is_file() and os.access(full, os.X_OK):
                return full
    return None


def candidate_executables(
    candidates: tuple[str, ...],
    *,
    env_var: str | None = None,
    root: Path = ROOT,
    search_dirs: list[Path] | None = None,
) -> list[Path]:
    """Every existing candidate in resolution order (TC-01: an unfit first hit must not hide a fit later one).
    An explicit env_var override is the only candidate."""
    if env_var and os.environ.get(env_var):
        explicit = Path(os.environ[env_var]).expanduser()
        return [explicit] if explicit.is_file() and os.access(explicit, os.X_OK) else []
    dirs = search_dirs if search_dirs is not None else _candidate_search_dirs(root)
    out: list[Path] = []
    seen: set = set()
    for cand in candidates:
        cpath = Path(cand)
        hits = [cpath] if cpath.is_absolute() else [d / cand for d in dirs]
        for full in hits:
            if full.is_file() and os.access(full, os.X_OK):
                key = str(full.resolve())
                if key not in seen:
                    seen.add(key)
                    out.append(full)
    return out


def _run_probe_cmd(cmd: list[str], *, stdin_text: str | None = None, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def _self_test_tool(family: str, name: str, exe: Path) -> tuple[bool, str | None, str]:
    if family == "z3":
        rc_v, out_v, err_v = _run_probe_cmd([str(exe), "--version"])
        banner = (out_v or err_v).splitlines()[0] if (out_v or err_v) else None
        if rc_v != 0:
            return False, banner, "Z3_VERSION_PROBE_FAILED"
        smt = "(set-logic QF_BV)\n(declare-const x (_ BitVec 8))\n(assert (not (= (bvadd x #x00) x)))\n(check-sat)\n"
        rc_s, out_s, _ = _run_probe_cmd([str(exe), "-in"], stdin_text=smt)
        if rc_s != 0 or out_s.strip() != "unsat":
            return False, banner, f"Z3_SELFTEST_FAILED:{out_s.strip() or rc_s}"
        return True, banner, "OK"

    rc, out, err = _run_probe_cmd([str(exe), "--version"])
    combined = out or err
    banner = combined.splitlines()[0] if combined else None
    if rc != 0 or not banner:
        return False, banner, f"VERSION_PROBE_FAILED:rc={rc}"
    if family == "alive2":
        rc_h, out_h, err_h = _run_probe_cmd([str(exe), "--help"])
        if rc_h != 0 or "alive2" not in (out_h + err_h).lower():
            return False, banner, "ALIVE2_IDENTITY_MISMATCH"
    if family == "lean4" and "lean" not in combined.lower() and "lake" not in combined.lower():
        return False, banner, "LEAN4_IDENTITY_MISMATCH"
    if family == "lld" and not re.match(r"^(Ubuntu |Debian |Homebrew )?LLD \d+", banner or ""):
        return False, banner, "LLD_IDENTITY_MISMATCH"          # C22-NR: a versioned name alone proves nothing
    return True, banner, "OK"


_FITNESS_CACHE: dict = {}

_C_PROBE = r"""
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
int main(void){ size_t n = sizeof(int32_t) * 10 + 2; printf("%zu %.6f\n", n, sqrt(2.0)); return 0; }
"""
_C_OBJ = "int superopt_probe_fn(int x){ return x * 3 + 1; }\n"
_ELF_MACHINE = {"aarch64-linux-gnu": 183, "riscv64-linux-gnu": 243}


def _elf_machine(path: Path) -> int | None:
    try:
        b = path.read_bytes()[:20]
    except OSError:
        return None
    if b[:4] != b"\x7fELF":
        return None
    return int.from_bytes(b[18:20], "little" if b[5] == 1 else "big")


def _fitness(family: str, name: str, exe: Path, helpers: dict) -> dict:
    """TC-01: does the tool do the job it is resolved for? Purpose-specific, never --version alone."""
    import tempfile
    checks: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="superopt-tc01-") as td:
        t = Path(td)
        if name == "clang":
            (t / "p.c").write_text(_C_PROBE)
            rc, _, err = _run_probe_cmd([str(exe), "-O1", str(t / "p.c"), "-lm", "-o", str(t / "p")], timeout=60)
            if rc != 0:
                checks["native_compile_link_run"] = f"FAIL:compile:{(err.splitlines() or ['?'])[0][:160]}"
            else:
                rc2, out2, _ = _run_probe_cmd([str(t / "p")])
                checks["native_compile_link_run"] = "PASS" if rc2 == 0 and out2.strip() == "42 1.414214" else f"FAIL:run:{rc2}:{out2[:40]}"
            (t / "o.c").write_text(_C_OBJ)
            for triple, mach in _ELF_MACHINE.items():
                o = t / f"o-{triple}.o"
                rc, _, err = _run_probe_cmd([str(exe), f"--target={triple}", "-ffreestanding", "-c", str(t / "o.c"), "-o", str(o)], timeout=60)
                got = _elf_machine(o) if rc == 0 else None
                checks[f"cross_object:{triple}"] = "PASS" if got == mach else f"FAIL:{rc}:{got}:{(err.splitlines() or [''])[0][:120]}"
            status = FIT if checks["native_compile_link_run"] == "PASS" else UNFIT
            return {"status": status, "purpose": "native_compilation", "checks": checks}
        if name == "llc":
            (t / "m.ll").write_text("define i32 @f(i32 %x) {\n  ret i32 %x\n}\n")
            rc, _, err = _run_probe_cmd([str(exe), "-filetype=obj", str(t / "m.ll"), "-o", str(t / "m.o")], timeout=60)
            checks["ir_to_object"] = "PASS" if rc == 0 and _elf_machine(t / "m.o") else f"FAIL:{rc}:{err[:120]}"
            return {"status": FIT if checks["ir_to_object"] == "PASS" else UNFIT, "purpose": "llvm_codegen", "checks": checks}
        if name == "llvm-objdump":
            cc = helpers.get("clang")
            if not cc:
                return {"status": FIT_NOT_TESTED, "purpose": "disassembly", "checks": {"disassemble_known_object": "NOT_TESTED:no fit clang"}}
            (t / "o.c").write_text(_C_OBJ)
            _run_probe_cmd([cc, "-c", str(t / "o.c"), "-o", str(t / "o.o")], timeout=60)
            rc, out, _ = _run_probe_cmd([str(exe), "-d", str(t / "o.o")])
            checks["disassemble_known_object"] = "PASS" if rc == 0 and "superopt_probe_fn" in out else f"FAIL:{rc}"
            return {"status": FIT if checks["disassemble_known_object"] == "PASS" else UNFIT, "purpose": "disassembly", "checks": checks}
        if family == "lld":                        # C22-NR: link a freestanding target executable with THIS linker
            cc = helpers.get("clang")
            if not cc:
                return {"status": FIT_NOT_TESTED, "purpose": "cross_freestanding_link",
                        "checks": {"link_freestanding_target": "NOT_TESTED:no fit clang"}}
            (t / "s.c").write_text("void _start(void){ for(;;); }\n")
            for triple, mach in _ELF_MACHINE.items():
                e = t / f"s-{triple}"
                rc, _, err = _run_probe_cmd([cc, f"--target={triple}", "-ffreestanding", "-nostdlib", "-static",
                                             "-fuse-ld=lld", f"--ld-path={exe}", str(t / "s.c"), "-o", str(e)], timeout=60)
                got = _elf_machine(e) if rc == 0 else None
                checks[f"link_freestanding:{triple}"] = ("PASS" if got == mach else
                                                         f"FAIL:{rc}:{got}:{(err.splitlines() or [''])[0][:120]}")
            ok = all(v == "PASS" for v in checks.values())
            return {"status": FIT if ok else UNFIT, "purpose": "cross_freestanding_link", "checks": checks}
        if name == "mlir-opt":
            rc, out, _ = _run_probe_cmd([str(exe)], stdin_text="module {}\n")
            checks["parse_print_module"] = "PASS" if rc == 0 and "module" in out else f"FAIL:{rc}"
            return {"status": FIT if checks["parse_print_module"] == "PASS" else UNFIT, "purpose": "mlir_lowering", "checks": checks}
        if name == "mlir-translate":
            rc, out, _ = _run_probe_cmd([str(exe), "--mlir-to-llvmir"], stdin_text="module {}\n")
            checks["mlir_to_llvmir"] = "PASS" if rc == 0 and "ModuleID" in out else f"FAIL:{rc}"
            return {"status": FIT if checks["mlir_to_llvmir"] == "PASS" else UNFIT, "purpose": "mlir_translation", "checks": checks}
        if family == "z3":
            sat = "(declare-const x Int)\n(assert (> x 2))\n(check-sat)\n"
            unsat = "(set-logic QF_BV)\n(declare-const x (_ BitVec 8))\n(assert (not (= (bvadd x #x00) x)))\n(check-sat)\n"
            _, o1, _ = _run_probe_cmd([str(exe), "-in"], stdin_text=sat)
            _, o2, _ = _run_probe_cmd([str(exe), "-in"], stdin_text=unsat)
            checks["sat_problem"] = "PASS" if o1.strip() == "sat" else f"FAIL:{o1.strip()[:20]}"
            checks["unsat_problem"] = "PASS" if o2.strip() == "unsat" else f"FAIL:{o2.strip()[:20]}"
            return {"status": FIT if all(v == "PASS" for v in checks.values()) else UNFIT, "purpose": "smt_solving", "checks": checks}
        if name == "lean":
            (t / "Good.lean").write_text("example : 1 + 1 = 2 := rfl\n")
            (t / "Bad.lean").write_text("example : 1 + 1 = 3 := rfl\n")
            rg, _, _ = _run_probe_cmd([str(exe), str(t / "Good.lean")], timeout=120)
            rb, _, _ = _run_probe_cmd([str(exe), str(t / "Bad.lean")], timeout=120)
            checks["accepts_valid_proof"] = "PASS" if rg == 0 else f"FAIL:{rg}"
            checks["rejects_invalid_proof"] = "PASS" if rb not in (0, -1) else f"FAIL:{rb}"
            return {"status": FIT if all(v == "PASS" for v in checks.values()) else UNFIT, "purpose": "proof_checking", "checks": checks}
        if family == "cross_gcc":                  # C-09: hosted static link against the target sysroot libm
            triple = name.split(":", 1)[1]
            (t / "p.c").write_text(_C_PROBE)
            rc, _, err = _run_probe_cmd([str(exe), "-O1", "-static", str(t / "p.c"), "-o", str(t / "p"), "-lm"], timeout=120)
            got = _elf_machine(t / "p") if rc == 0 else None
            checks["static_libm_link"] = ("PASS" if got == _ELF_MACHINE[triple] else
                                          f"FAIL:{rc}:{got}:{(err.splitlines() or [''])[0][:120]}")
            return {"status": FIT if checks["static_libm_link"] == "PASS" else UNFIT, "purpose": "cross_hosted_link", "checks": checks}
        if family == "qemu":                       # C-09: run a known target program, exact output
            triple = name.split(":", 1)[1]
            gcc = helpers.get(f"cross_gcc:{triple}")
            if not gcc:
                return {"status": FIT_NOT_TESTED, "purpose": "user_mode_emulation",
                        "checks": {"run_known_program": "NOT_TESTED:no fit cross gcc"}}
            (t / "p.c").write_text(_C_PROBE)
            _run_probe_cmd([gcc, "-O1", "-static", str(t / "p.c"), "-o", str(t / "p"), "-lm"], timeout=120)
            rc, out, _ = _run_probe_cmd([str(exe), str(t / "p")], timeout=120)
            checks["run_known_program"] = "PASS" if rc == 0 and out.strip() == "42 1.414214" else f"FAIL:{rc}:{out[:40]}"
            return {"status": FIT if checks["run_known_program"] == "PASS" else UNFIT, "purpose": "user_mode_emulation", "checks": checks}
        if name == "rustc":
            (t / "m.rs").write_text('fn main(){ println!("{}", 6 * 7); }\n')
            rc, _, err = _run_probe_cmd([str(exe), str(t / "m.rs"), "-o", str(t / "m")], timeout=120)
            rc2, out2, _ = _run_probe_cmd([str(t / "m")]) if rc == 0 else (rc, "", err)
            checks["compile_run"] = "PASS" if rc2 == 0 and out2.strip() == "42" else f"FAIL:{rc}:{rc2}"
            return {"status": FIT if checks["compile_run"] == "PASS" else UNFIT, "purpose": "rust_build", "checks": checks}
    return {"status": FIT_NOT_TESTED, "purpose": "identity_and_version_only", "checks": {}}


def manifest_path_for(root: Path = ROOT) -> Path:
    """C-24-A: delegates to the one selector in runtime.build_info (old and new circuits agree)."""
    from runtime.build_info import distribution_manifest_path
    return distribution_manifest_path(root)


def _merged_tools(data: dict) -> dict:
    """C-24-A: legacy inventory (system_tools, exactly build_info.SYSTEM_TOOLS in a 2.5.0 manifest) plus the new
    contract's pins (contract_tools). A name present in both with different digests is a manifest defect: the
    entry is dropped, so the tool can never be VERIFIED in EXACT from a contradictory manifest."""
    a = {k: v for k, v in (data.get("system_tools") or {}).items() if isinstance(v, dict) and v.get("sha256")}
    b = {k: v for k, v in (data.get("contract_tools") or {}).items() if isinstance(v, dict) and v.get("sha256")}
    out = dict(a)
    for k, v in b.items():
        if k in out and out[k]["sha256"] != v["sha256"]:
            out.pop(k)
            continue
        out[k] = v
    return out


def _release_status(root: Path) -> str:
    try:
        return json.loads(manifest_path_for(root).read_text()).get("release_status") or "UNSPECIFIED"
    except (OSError, ValueError):
        return "UNREADABLE"


def audit_distribution_manifest(root: Path = ROOT) -> dict[str, Any]:
    manifest_path = manifest_path_for(root)
    if not manifest_path.is_file():
        return {
            "status": STATUS_MISSING,
            "code": "ENV_MISSING:DISTRIBUTION_MANIFEST_MISSING",
            "expected_version": VERSION,
            "manifest_version": None,
            "system_tools": {},
        }
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": STATUS_DRIFT,
            "code": f"TOOLCHAIN_DRIFT:DISTRIBUTION_MANIFEST_CORRUPT:{exc}",
            "expected_version": VERSION,
            "manifest_version": None,
            "system_tools": {},
        }
    mver = data.get("version")
    if mver != VERSION:
        return {
            "status": STATUS_DRIFT,
            "code": f"TOOLCHAIN_DRIFT:DISTRIBUTION_VERSION_MISMATCH:{mver}!={VERSION}",
            "expected_version": VERSION,
            "manifest_version": mver,
            "system_tools": _merged_tools(data),
            "alive2_sha256": data.get("alive2_sha256"),
            "sysroots": data.get("sysroots") or {},      # C-20
        }
    return {
        "status": STATUS_VERIFIED,
        "code": "OK",
        "expected_version": VERSION,
        "manifest_version": mver,
        "system_tools": _merged_tools(data),
        "alive2_sha256": data.get("alive2_sha256"),
        "sysroots": data.get("sysroots") or {},          # C-20
    }


def evaluate_toolchain_contract(
    root: Path = ROOT,
    *,
    search_dirs: list[Path] | None = None,
    enforce_manifest_hashes: bool | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """TC-01 + S07-F06: identity (sha256 vs manifest), fitness (purpose probe) and compatibility (banner)
    per tool; the mode decides what blocks. enforce_manifest_hashes=True means EXACT_REPRODUCTION,
    False means VERIFIED_COMPATIBILITY (kept for existing callers); otherwise SUPEROPT_TOOLCHAIN_MODE."""
    if mode is None:
        mode = MODE_EXACT if enforce_manifest_hashes is True else MODE_COMPAT if enforce_manifest_hashes is False else toolchain_mode()
    if mode not in MODES:
        raise ValueError(f"UNKNOWN_TOOLCHAIN_MODE:{mode}")
    manifest = audit_distribution_manifest(root)
    manifest_tools = manifest.get("system_tools") if isinstance(manifest.get("system_tools"), dict) else {}

    specs: list[tuple[str, str, tuple[str, ...], str]] = [
        ("clang", "llvm_clang", ("clang-22", "clang-21", "clang"), "SUPEROPT_CLANG"),
        ("llc", "llvm_clang", ("llc-22", "llc-21", "llc"), "SUPEROPT_LLC"),
        ("llvm-mca", "llvm_clang", ("llvm-mca-22", "llvm-mca-21", "llvm-mca"), "SUPEROPT_LLVM_MCA"),
        ("llvm-objdump", "llvm_clang", ("llvm-objdump-22", "llvm-objdump-21", "llvm-objdump"), "SUPEROPT_LLVM_OBJDUMP"),
        # C22-NR: the linker of the freestanding cross path; Ubuntu ships LLVM 22's lld as ld.lld-22 only
        ("ld.lld", "lld", ("ld.lld-22", "ld.lld-21", "ld.lld"), "SUPEROPT_LD_LLD"),
        ("mlir-opt", "mlir", ("mlir-opt-22", "mlir-opt-21", "mlir-opt"), "SUPEROPT_MLIR_OPT"),
        ("mlir-translate", "mlir", ("mlir-translate-22", "mlir-translate-21", "mlir-translate"), "SUPEROPT_MLIR_TRANSLATE"),
        ("z3", "z3", ("z3",), "SUPEROPT_Z3"),
        ("alive-tv", "alive2", ("alive-tv",), "SUPEROPT_ALIVE_TV"),
        ("lean", "lean4", ("lean",), "SUPEROPT_LEAN"),
        ("lake", "lean4", ("lake",), "SUPEROPT_LAKE"),
        ("rustc", "rust_cargo", ("rustc",), "SUPEROPT_RUSTC"),
        ("cargo", "rust_cargo", ("cargo",), "SUPEROPT_CARGO"),
        # C-09: tools of the hosted cross-execution path (C-08) are contracted like every other tool
        ("cross_gcc:aarch64-linux-gnu", "cross_gcc", ("aarch64-linux-gnu-gcc",), "SUPEROPT_CROSS_GCC_AARCH64"),
        ("cross_gcc:riscv64-linux-gnu", "cross_gcc", ("riscv64-linux-gnu-gcc",), "SUPEROPT_CROSS_GCC_RISCV64"),
        ("qemu:aarch64-linux-gnu", "qemu", ("qemu-aarch64",), "SUPEROPT_QEMU_AARCH64"),
        ("qemu:riscv64-linux-gnu", "qemu", ("qemu-riscv64",), "SUPEROPT_QEMU_RISCV64"),
    ]

    probes: dict[str, ToolProbeResult] = {}
    helpers: dict[str, str] = {}
    for logical_name, family, candidates, env_var in specs:
        cands = candidate_executables(candidates, env_var=env_var, root=root, search_dirs=search_dirs)
        if not cands:
            probes[logical_name] = ToolProbeResult(
                name=logical_name, family=family, status=STATUS_MISSING,
                reason=f"ENV_MISSING:{logical_name.upper().replace('-', '_').replace(':', '_')}_MISSING")
            continue
        rejected: list[dict] = []
        chosen: ToolProbeResult | None = None
        for exe in cands:
            resolved = exe.resolve()             # identity: the real file (sha256)
            actual_sha = digest(resolved)
            # invoke through the found path, not the symlink target: multicall binaries (rustup, clang)
            # dispatch on argv[0]
            resolved = Path(os.path.abspath(exe))
            ok, banner, probe_reason = _self_test_tool(family, logical_name, resolved)
            if not ok:
                rejected.append({"path": str(resolved), "sha256": actual_sha, "reason": f"TOOLCHAIN_DRIFT:{probe_reason}"})
                continue
            expected_sha: str | None = None
            if logical_name == "alive-tv":
                expected_sha = manifest.get("alive2_sha256")
            else:
                for cand in candidates:
                    if cand in manifest_tools and isinstance(manifest_tools[cand], dict):
                        expected_sha = manifest_tools[cand].get("sha256")
                        break
            if not (expected_sha and re.fullmatch(r"[0-9a-f]{64}", expected_sha)):
                identity = "NO_MANIFEST_ENTRY"
            else:
                identity = "MATCH" if actual_sha == expected_sha else "MISMATCH"
            if mode == MODE_EXACT and identity == "MATCH" and manifest["status"] != STATUS_VERIFIED:
                # C-20: a manifest for another version (or corrupt/missing) pins nothing for this build
                identity = "MANIFEST_NOT_VALID"
            if mode == MODE_EXACT and identity != "MATCH":
                why = (f"TOOLCHAIN_DRIFT:SHA256_MISMATCH:{logical_name}" if identity == "MISMATCH" else
                       f"TOOLCHAIN_DRIFT:NO_MANIFEST_ENTRY:{logical_name}" if identity == "NO_MANIFEST_ENTRY" else
                       f"TOOLCHAIN_DRIFT:MANIFEST_NOT_VALID:{manifest['code']}:{logical_name}")
                rejected.append({"path": str(resolved), "sha256": actual_sha, "reason": why,
                                 "manifest_expected_sha256": expected_sha, "banner": banner})
                continue
            key = (str(resolved), actual_sha, logical_name, tuple(sorted(helpers.items())))
            if key not in _FITNESS_CACHE:
                _FITNESS_CACHE[key] = _fitness(family, logical_name, resolved, helpers)
            fit = _FITNESS_CACHE[key]
            if fit["status"] == UNFIT:
                bad = next((f"{k}:{v}" for k, v in fit["checks"].items() if v != "PASS"), "?")
                rejected.append({"path": str(resolved), "sha256": actual_sha, "reason": f"TOOLCHAIN_DRIFT:TOOL_UNFIT:{fit['purpose']}:{bad}",
                                 "fitness": fit, "banner": banner})
                continue
            chosen = ToolProbeResult(
                name=logical_name, family=family, status=STATUS_VERIFIED, reason="OK",
                resolved_path=str(resolved), version_banner=banner, sha256=actual_sha,
                manifest_expected_sha256=expected_sha, self_test_passed=True,
                identity=identity, fitness=fit, rejected=rejected or None)
            break
        if chosen is None:
            first = rejected[0]
            chosen = ToolProbeResult(
                name=logical_name, family=family, status=STATUS_DRIFT, reason=first["reason"],
                resolved_path=first["path"], version_banner=first.get("banner"), sha256=first["sha256"],
                manifest_expected_sha256=first.get("manifest_expected_sha256"), self_test_passed=False,
                fitness=first.get("fitness"), rejected=rejected)
        probes[logical_name] = chosen
        if logical_name == "clang" and chosen.status == STATUS_VERIFIED:
            helpers["clang"] = chosen.resolved_path
        if family == "cross_gcc" and chosen.status == STATUS_VERIFIED:
            helpers[logical_name] = chosen.resolved_path

    def _cap(required_tools: tuple[str, ...]) -> dict[str, Any]:
        missing = [t for t in required_tools if probes[t].status == STATUS_MISSING]
        drifted = [t for t in required_tools if probes[t].status == STATUS_DRIFT]
        if drifted:
            return {"status": "HOLD", "domain": STATUS_DRIFT, "reason": probes[drifted[0]].reason, "tools": list(required_tools)}
        if missing:
            return {"status": "ABSTAIN", "domain": STATUS_MISSING, "reason": probes[missing[0]].reason, "tools": list(required_tools)}
        nt = [t for t in required_tools if (probes[t].fitness or {}).get("status") == FIT_NOT_TESTED]
        return {"status": "READY", "domain": STATUS_VERIFIED, "reason": "OK", "tools": list(required_tools),
                "fitness_not_tested": nt}

    def _cross(triple: str) -> dict[str, Any]:
        c = probes["clang"]
        if c.status != STATUS_VERIFIED:
            return _cap(("clang",)) | {"purpose": f"cross_object:{triple}"}
        chk = ((c.fitness or {}).get("checks") or {}).get(f"cross_object:{triple}", "NOT_TESTED")
        if chk == "PASS":
            return {"status": "READY", "domain": STATUS_VERIFIED, "reason": "OK", "tools": ["clang"], "fitness_not_tested": []}
        return {"status": "ABSTAIN", "domain": STATUS_MISSING, "reason": f"ENV_MISSING:CROSS_TARGET_UNSUPPORTED:{triple}:{chk}", "tools": ["clang"]}

    def _cross_exec(triple: str) -> dict[str, Any]:
        """C-09: hosted execution of a cross object (C-08): clang cross object + cross gcc + qemu + sysroot libm."""
        obj = _cross(triple)
        if obj["status"] != "READY":
            return obj | {"purpose": f"cross_execute:{triple}"}
        cap = _cap((f"cross_gcc:{triple}", f"qemu:{triple}"))
        if cap["status"] != "READY":
            return cap
        if cap.get("fitness_not_tested"):
            return {"status": "ABSTAIN", "domain": STATUS_MISSING, "tools": cap["tools"],
                    "reason": f"ENV_MISSING:FITNESS_NOT_TESTED:{','.join(cap['fitness_not_tested'])}"}
        from runtime.numeric_characterization import target_conditions
        sysroot = target_conditions(triple)
        if sysroot is None:
            return {"status": "ABSTAIN", "domain": STATUS_MISSING, "reason": f"ENV_MISSING:SYSROOT_MISSING:{triple}",
                    "tools": cap["tools"]}
        pin = (manifest.get("sysroots") or {}).get(triple) or {}          # C-20
        sysroot_identity = ("NO_MANIFEST_ENTRY" if not pin.get("libm_a_sha256") else
                            "MATCH" if pin["libm_a_sha256"] == sysroot["libm_a_sha256"] else "MISMATCH")
        if mode == MODE_EXACT and sysroot_identity != "MATCH":
            return {"status": "HOLD", "domain": STATUS_DRIFT, "tools": cap["tools"],
                    "reason": f"TOOLCHAIN_DRIFT:SYSROOT_{sysroot_identity}:{triple}",
                    "sysroot": {"actual": sysroot["libm_a_sha256"], "pinned": pin.get("libm_a_sha256")}}
        return {"status": "READY", "domain": STATUS_VERIFIED, "reason": "OK", "tools": ["clang", *cap["tools"]],
                "fitness_not_tested": [], "provenance": {
                    "sysroot_identity": sysroot_identity, "sysroot_pinned_sha256": pin.get("libm_a_sha256"),
                    "cross_gcc_identity": probes[f"cross_gcc:{triple}"].identity,
                    "qemu_identity": probes[f"qemu:{triple}"].identity,
                    "qemu_path": probes[f"qemu:{triple}"].resolved_path,
                    "sysroot_libm_a_sha256": sysroot["libm_a_sha256"], "sysroot_libm_a_members": sysroot["libm_a_members"],
                    "cross_gcc": {"sha256": probes[f"cross_gcc:{triple}"].sha256, "banner": probes[f"cross_gcc:{triple}"].version_banner},
                    "qemu": {"sha256": probes[f"qemu:{triple}"].sha256, "banner": probes[f"qemu:{triple}"].version_banner},
                    "execution": "QEMU_EMULATED"}}

    capabilities = {
        "cross_execute_aarch64": _cross_exec("aarch64-linux-gnu"),
        "cross_execute_riscv64": _cross_exec("riscv64-linux-gnu"),
        "cross_compile_aarch64": _cross("aarch64-linux-gnu"),
        "cross_compile_riscv64": _cross("riscv64-linux-gnu"),
        "smt_z3_verification": _cap(("z3",)),
        "native_codegen_avx512": _cap(("clang", "llc", "mlir-opt", "mlir-translate")),
        "hardware_mca_and_isa_audit": _cap(("llvm-mca", "llvm-objdump")),
        "alive2_translation_validation": _cap(("alive-tv",)),
        "lean4_kernel_proofs": _cap(("lean", "lake")),
        "rust_egraph_saturation": _cap(("rustc", "cargo")),
    }

    return {
        "contract_version": "04.1",              # schema-compatible: fields only added
        "contract_revision": "04.1+INT-TC-01+S07-F06",
        "compiler_version": VERSION,
        "mode": mode,
        "certifying": mode != MODE_RESEARCH,
        "manifest": {
            "status": manifest["status"],
            "code": manifest["code"],
            "expected_version": manifest["expected_version"],
            "manifest_version": manifest["manifest_version"],
            "manifest_file": manifest_path_for(root).name,                       # C-24
            "release_status": _release_status(root),
        },
        "tools": {k: v.to_dict() for k, v in probes.items()},
        "capabilities": capabilities,
    }


def classify_execution_error(
    error_text: str,
    *,
    contract: dict[str, Any] | None = None,
    required_capability: str | None = None,
) -> dict[str, str]:
    """Classify a failure into TOOLCHAIN_DRIFT, ENV_MISSING, VERIFIER_ABSTAIN, CPU_CONTRACT or COMPILER_DEFECT
    (INT F15/F17: the single table in runtime/failure_domains.py; a capability that is not READY decides first
    for otherwise unexplained failures)."""
    from runtime.failure_domains import COMPILER_DEFECT, domain_of, pre_cause
    msg = error_text or ""
    cause = pre_cause(msg) or ("VERIFIER_ABSTAIN" if ("'ABSTAIN' ==" in msg or "VERIFIER_ABSTAIN" in msg) else None)
    if cause is not None:
        domain, code = domain_of(cause)
        if domain != COMPILER_DEFECT:
            if domain == STATUS_DRIFT:
                first = msg.splitlines()[0][:120] if msg.splitlines() else "DRIFT"
                return {"domain": STATUS_DRIFT, "code": f"{STATUS_DRIFT}:{first}"}
            return {"domain": domain, "code": code}
    if contract and required_capability:
        cap = (contract.get("capabilities") or {}).get(required_capability)
        if isinstance(cap, dict) and cap.get("status") != "READY":
            return {"domain": cap["domain"], "code": cap["reason"]}
    return {"domain": STATUS_DEFECT, "code": f"{STATUS_DEFECT}:PASS_OR_INVARIANT_FAILURE"}
