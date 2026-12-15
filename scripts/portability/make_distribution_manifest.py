"""C-24: produce DISTRIBUTION-<version>.json from the tools actually present on this host.

    python3 scripts/portability/make_distribution_manifest.py 2.5.0 OUT.json

It records what is here; it never invents a tool. Absent tools are listed as ABSENT. The result is a PREPARED
manifest (release_status PREPARED_NOT_RELEASED, production_release HOLD), not a release."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_PATH_TOOLS = ["clang", "clang++", "llc", "llvm-objdump", "llvm-mca", "ld.lld", "mlir-opt", "mlir-translate",
                      "gcc", "cc", "aarch64-linux-gnu-gcc", "riscv64-linux-gnu-gcc", "qemu-aarch64", "qemu-riscv64",
                      "rustc", "cargo", "lean", "lake", "z3", "alive-tv", "gdb", "python3"]
LLVM22 = ["clang-22", "llc-22", "opt-22", "mlir-opt-22", "mlir-translate-22", "llvm-objdump-22", "llvm-mca-22", "ld.lld-22"]
PY_DEPS = {"cvc5": "1.5.0", "ml_dtypes": "0.7.0", "mpmath": "1.4.1", "numpy": "2.5.3", "z3-solver": "5.5.0.0"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def banner(p: str) -> str | None:
    for arg in ("--version", "-version"):
        try:
            r = subprocess.run([p, arg], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        line = (r.stdout or r.stderr).strip().splitlines()
        if line:
            return line[0][:160]
    return None


def origin(real: Path) -> dict:
    r = subprocess.run(["dpkg", "-S", str(real)], capture_output=True, text=True)
    if r.returncode == 0 and ":" in r.stdout:
        pkg = r.stdout.split(":")[0].strip()
        ver = subprocess.run(["dpkg-query", "-W", "-f=${Version}", pkg], capture_output=True, text=True).stdout.strip()
        src = "apt.llvm.org" if "llvm-toolchain" in subprocess.run(["apt-cache", "policy", pkg], capture_output=True,
                                                                     text=True).stdout and str(real).startswith("/opt") else "ubuntu"
        return {"kind": "dpkg", "package": pkg, "version": ver, "source": src}
    if "/.cargo/" in str(real) or real.name == "rustup":
        return {"kind": "rustup", "toolchain": subprocess.run(["rustup", "show", "active-toolchain"], capture_output=True,
                                                              text=True).stdout.strip()}
    if str(real).startswith("/usr/local/bin/z3"):
        return {"kind": "pypi-wheel", "package": "z3-solver", "version": PY_DEPS["z3-solver"]}
    return {"kind": "unknown"}


def tool(name: str, path: str | None) -> dict:
    if not path:
        return {"status": "ABSENT"}
    real = Path(os.path.realpath(path))
    return {"status": "PRESENT", "path": path, "resolved": str(real), "sha256": sha(real), "banner": banner(path),
            "origin": origin(real)}


def release_identity(root: Path, old: dict) -> dict:
    """C-24-B: the fields of the 2.4.0 manifest that runtime consumers read (cli.py: source_commit), with values
    that are true for a PREPARED manifest: source_commit = the code revision it is completed from (an existing
    commit, not a release tag); hashes of the lock files as they are; absent inputs recorded as null."""
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    tree = subprocess.run(["git", "-C", str(root), "rev-parse", head + "^{tree}"], capture_output=True, text=True,
                          check=True).stdout.strip()
    dep = root / "deps" / "DEPENDENCIES_SHA256SUMS"
    return {"source_commit": head, "source_tree": tree,
            "source_commit_role": "code revision this prepared manifest was completed from; not a release tag",
            "alive2_revision": old.get("alive2_revision"),
            "cargo_lock_sha256": sha(root / "engine" / "egraph" / "Cargo.lock"),
            "python_hash_lock_sha256": sha(root / "requirements.hashed.lock"),
            "dependency_manifest_sha256": sha(dep) if dep.is_file() else None,
            "global_target_110": "NOT_PROVEN",
            "source_rebuild": "NOT_REBUILT:PREPARED_NOT_RELEASED"}


def main(version: str, out: Path) -> dict:
    from runtime.numeric_characterization import machine_conditions, target_conditions
    tools = {t: tool(t, shutil.which(t)) for t in DEFAULT_PATH_TOOLS}
    shim = Path("/opt/llvm22-shim")
    llvm22 = {t: tool(t, str(shim / t) if (shim / t).exists() else None) for t in LLVM22}
    llvm22_pkgs = subprocess.run(["dpkg-query", "-W", "-f=${Package} ${Version}\n", "clang-22", "llvm-22", "mlir-22-tools",
                                  "libmlir-22", "libllvm22", "lld-22"], capture_output=True, text=True).stdout.split("\n")
    host = machine_conditions()
    glibc = subprocess.run(["dpkg-query", "-W", "-f=${Package} ${Version}\n", "libc6", "libc-bin", "libc6-dev"],
                           capture_output=True, text=True).stdout.strip().splitlines()
    sysroots = {}
    for tri in ("aarch64-linux-gnu", "riscv64-linux-gnu"):
        c = target_conditions(tri)
        sysroots[tri] = ({"status": "ABSENT"} if c is None else
                         {"status": "PRESENT", "libm_a_sha256": c["libm_a_sha256"], "libm_a_members": c["libm_a_members"]})
    from runtime.build_info import SYSTEM_TOOLS
    legacy = {}
    for name in sorted(SYSTEM_TOOLS):
        t = tool(name, shutil.which(name))
        legacy[name] = ({"path": t["resolved"], "sha256": t["sha256"]} if t["status"] == "PRESENT"
                        else {"status": "ABSENT"})
    assets = {}
    for rel in ("toolchain/alive-tv", "engine/egraph/target/release/superopt-egraph",
                "runtime/assets/dispatch-policy.json", "runtime/assets/llvm_baseline/kernel.so"):
        p = ROOT / rel
        assets[rel] = sha(p) if p.is_file() else None
    old = json.loads((ROOT / "DISTRIBUTION.json").read_text())
    pydeps = {k: dict(v) for k, v in (old.get("verification_python_deps") or {}).items()}
    import importlib.metadata as md
    for k, v in pydeps.items():
        try:
            v["installed_version"] = md.version(k)
        except md.PackageNotFoundError:
            v["installed_version"] = None
    m = {
        "version": version,
        "release_status": "PREPARED_NOT_RELEASED",
        "production_release": "HOLD",
        "note": "Prepared toolchain manifest for the 2.5.0 code line (C-24). Not a release; DISTRIBUTION.json (2.4.0) unchanged.",
        "prepared_on": {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machine": platform.machine(),
                        "os": platform.platform()},
        "generator": {"script": "scripts/portability/make_distribution_manifest.py",
                      "sha256": sha(Path(__file__).resolve())},
        # old circuit (runtime/build_info.verify_system_tools): EXACTLY the SYSTEM_TOOLS inventory, resolved on the
        # effective PATH of this run; a tool that is not there is recorded ABSENT (fails closed), never invented
        "system_tools": legacy,
        # new circuit (runtime/toolchain_contract): candidate names actually present
        "contract_tools": {k: {"path": v["resolved"], "sha256": v["sha256"]} for k, v in tools.items() if v["status"] == "PRESENT"},
        "alive2_sha256": assets["toolchain/alive-tv"],
        "egraph_sha256": assets["engine/egraph/target/release/superopt-egraph"],
        "dispatch_policy_sha256": assets["runtime/assets/dispatch-policy.json"],
        "baseline_sha256": assets["runtime/assets/llvm_baseline/kernel.so"],
        "asset_status": {k: ("PRESENT" if v else "ABSENT") for k, v in assets.items()},
        "measured_path": os.environ.get("PATH", ""),
        "tools_detail": tools,
        "llvm22_isolated": {"bin": str(shim), "tools": llvm22, "packages": [l for l in llvm22_pkgs if l],
                            "source": "apt.llvm.org llvm-toolchain-noble-22 (C-18)",
                            "note": "not on the default PATH; used by the C-18/C-26 static checks via LLVM22_BIN"},
        "absent_on_this_host": sorted([k for k, v in tools.items() if v["status"] == "ABSENT"]),
        "host_libm": {"glibc": host.get("glibc"), "libm_path": host.get("libm_path"), "libm_sha256": host.get("libm_sha256"),
                      "packages": glibc},
        "sysroots": sysroots,
        "verification_python_deps": pydeps,
        "python_version": platform.python_version(),
        "architectures": {
            "x86_64": "NATIVE_EXECUTION on this host (scalar_c, avx2_generic, avx512_generic); Tiger Lake-gated frontend kernels NOT_TESTED",
            "aarch64": "QEMU_EMULATED (qemu-user) here; NATIVE_EXECUTION only where an arm64 host runs it (CI runner, C-28)",
            "riscv64": "QEMU_EMULATED only"},
    }
    m |= release_identity(ROOT, old)
    out.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    return m


if __name__ == "__main__":
    r = main(sys.argv[1], Path(sys.argv[2]))
    print(json.dumps({"absent": r["absent_on_this_host"], "contract_pinned": len(r["contract_tools"]),
                      "legacy_absent": [k for k, v in r["system_tools"].items() if v.get("status") == "ABSENT"]}))
