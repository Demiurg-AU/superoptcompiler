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
    return True, banner, "OK"


def audit_distribution_manifest(root: Path = ROOT) -> dict[str, Any]:
    manifest_path = root / "DISTRIBUTION.json"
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
            "system_tools": data.get("system_tools") or {},
            "alive2_sha256": data.get("alive2_sha256"),
        }
    return {
        "status": STATUS_VERIFIED,
        "code": "OK",
        "expected_version": VERSION,
        "manifest_version": mver,
        "system_tools": data.get("system_tools") or {},
        "alive2_sha256": data.get("alive2_sha256"),
    }


def evaluate_toolchain_contract(
    root: Path = ROOT,
    *,
    search_dirs: list[Path] | None = None,
    enforce_manifest_hashes: bool = True,
) -> dict[str, Any]:
    manifest = audit_distribution_manifest(root)
    manifest_tools = manifest.get("system_tools") if isinstance(manifest.get("system_tools"), dict) else {}

    specs: list[tuple[str, str, tuple[str, ...], str]] = [
        ("clang", "llvm_clang", ("clang-22", "clang-21", "clang"), "SUPEROPT_CLANG"),
        ("llc", "llvm_clang", ("llc-22", "llc-21", "llc"), "SUPEROPT_LLC"),
        ("llvm-mca", "llvm_clang", ("llvm-mca-22", "llvm-mca-21", "llvm-mca"), "SUPEROPT_LLVM_MCA"),
        ("llvm-objdump", "llvm_clang", ("llvm-objdump-22", "llvm-objdump-21", "llvm-objdump"), "SUPEROPT_LLVM_OBJDUMP"),
        ("mlir-opt", "mlir", ("mlir-opt-22", "mlir-opt-21", "mlir-opt"), "SUPEROPT_MLIR_OPT"),
        ("mlir-translate", "mlir", ("mlir-translate-22", "mlir-translate-21", "mlir-translate"), "SUPEROPT_MLIR_TRANSLATE"),
        ("z3", "z3", ("z3",), "SUPEROPT_Z3"),
        ("alive-tv", "alive2", ("alive-tv",), "SUPEROPT_ALIVE_TV"),
        ("lean", "lean4", ("lean",), "SUPEROPT_LEAN"),
        ("lake", "lean4", ("lake",), "SUPEROPT_LAKE"),
        ("rustc", "rust_cargo", ("rustc",), "SUPEROPT_RUSTC"),
        ("cargo", "rust_cargo", ("cargo",), "SUPEROPT_CARGO"),
    ]

    probes: dict[str, ToolProbeResult] = {}
    for logical_name, family, candidates, env_var in specs:
        exe = resolve_executable(candidates, env_var=env_var, root=root, search_dirs=search_dirs)
        if exe is None:
            probes[logical_name] = ToolProbeResult(
                name=logical_name,
                family=family,
                status=STATUS_MISSING,
                reason=f"ENV_MISSING:{logical_name.upper().replace('-', '_')}_MISSING",
            )
            continue

        resolved = exe.resolve()
        actual_sha = digest(resolved)
        ok, banner, probe_reason = _self_test_tool(family, logical_name, resolved)
        if not ok:
            probes[logical_name] = ToolProbeResult(
                name=logical_name,
                family=family,
                status=STATUS_DRIFT,
                reason=f"TOOLCHAIN_DRIFT:{probe_reason}",
                resolved_path=str(resolved),
                version_banner=banner,
                sha256=actual_sha,
                self_test_passed=False,
            )
            continue

        expected_sha: str | None = None
        if logical_name == "alive-tv":
            expected_sha = manifest.get("alive2_sha256")
        else:
            for cand in candidates:
                if cand in manifest_tools and isinstance(manifest_tools[cand], dict):
                    expected_sha = manifest_tools[cand].get("sha256")
                    break

        if enforce_manifest_hashes and expected_sha and re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            if actual_sha != expected_sha:
                probes[logical_name] = ToolProbeResult(
                    name=logical_name,
                    family=family,
                    status=STATUS_DRIFT,
                    reason=f"TOOLCHAIN_DRIFT:SHA256_MISMATCH:{logical_name}",
                    resolved_path=str(resolved),
                    version_banner=banner,
                    sha256=actual_sha,
                    manifest_expected_sha256=expected_sha,
                    self_test_passed=True,
                )
                continue

        probes[logical_name] = ToolProbeResult(
            name=logical_name,
            family=family,
            status=STATUS_VERIFIED,
            reason="OK",
            resolved_path=str(resolved),
            version_banner=banner,
            sha256=actual_sha,
            manifest_expected_sha256=expected_sha,
            self_test_passed=True,
        )

    def _cap(required_tools: tuple[str, ...]) -> dict[str, Any]:
        missing = [t for t in required_tools if probes[t].status == STATUS_MISSING]
        drifted = [t for t in required_tools if probes[t].status == STATUS_DRIFT]
        if drifted:
            return {"status": "HOLD", "domain": STATUS_DRIFT, "reason": probes[drifted[0]].reason, "tools": list(required_tools)}
        if missing:
            return {"status": "ABSTAIN", "domain": STATUS_MISSING, "reason": probes[missing[0]].reason, "tools": list(required_tools)}
        return {"status": "READY", "domain": STATUS_VERIFIED, "reason": "OK", "tools": list(required_tools)}

    capabilities = {
        "smt_z3_verification": _cap(("z3",)),
        "native_codegen_avx512": _cap(("clang", "llc", "mlir-opt", "mlir-translate")),
        "hardware_mca_and_isa_audit": _cap(("llvm-mca", "llvm-objdump")),
        "alive2_translation_validation": _cap(("alive-tv",)),
        "lean4_kernel_proofs": _cap(("lean", "lake")),
        "rust_egraph_saturation": _cap(("rustc", "cargo")),
    }

    return {
        "contract_version": "04.1",
        "compiler_version": VERSION,
        "manifest": {
            "status": manifest["status"],
            "code": manifest["code"],
            "expected_version": manifest["expected_version"],
            "manifest_version": manifest["manifest_version"],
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
    """Classify a failure strictly into TOOLCHAIN_DRIFT, ENV_MISSING, VERIFIER_ABSTAIN, or COMPILER_DEFECT."""
    msg = error_text or ""
    if "DISTRIBUTION_VERSION_MISMATCH" in msg or "TOOLCHAIN_DRIFT" in msg:
        first = msg.splitlines()[0][:120] if msg.splitlines() else "DRIFT"
        return {"domain": STATUS_DRIFT, "code": f"{STATUS_DRIFT}:{first}"}
    if "ALIVE_TV_MISSING" in msg or "alive-tv" in msg.lower():
        return {"domain": STATUS_MISSING, "code": "ENV_MISSING:ALIVE2_MISSING"}
    if re.search(r"No such file or directory: '[A-Za-z0-9+._-]+(?:-22|-21)?'", msg):
        return {"domain": STATUS_MISSING, "code": "ENV_MISSING:LLVM_TOOL_MISSING"}
    if "'ABSTAIN' ==" in msg or "VERIFIER_ABSTAIN" in msg:
        return {"domain": "VERIFIER_ABSTAIN", "code": "VERIFIER_ABSTAIN"}
    if contract and required_capability:
        cap = (contract.get("capabilities") or {}).get(required_capability)
        if isinstance(cap, dict) and cap.get("status") != "READY":
            return {"domain": cap["domain"], "code": cap["reason"]}
    return {"domain": STATUS_DEFECT, "code": f"{STATUS_DEFECT}:PASS_OR_INVARIANT_FAILURE"}
