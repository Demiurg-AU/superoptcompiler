"""One version and generated, package-local provenance (trusted local distribution)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.18.3"


def digest(path):
    h = hashlib.sha256()
    buf = bytearray(4 * 1024 * 1024)
    mv = memoryview(buf)
    with open(path, "rb", buffering=0) as stream:
        while True:
            n = stream.readinto(mv)
            if not n:
                break
            h.update(mv[:n])
    return h.hexdigest()


def provenance(root=ROOT):
    data = json.loads((root / "DISTRIBUTION.json").read_text())
    if data.get("version") != VERSION:
        raise RuntimeError("DISTRIBUTION_VERSION_MISMATCH")
    return data


def verify_assets(root=ROOT):
    data = provenance(root)
    files = {
        "toolchain/alive-tv": data["alive2_sha256"],
        "engine/egraph/target/release/superopt-egraph": data["egraph_sha256"],
        "runtime/assets/dispatch-policy.json": data["dispatch_policy_sha256"],
        "runtime/assets/llvm_baseline/kernel.so": data["baseline_sha256"],
    }
    for name, expected in files.items():
        if digest(root / name) != expected:
            raise RuntimeError("ASSET_INTEGRITY_FAILURE:" + name)
    return data


SYSTEM_TOOLS = frozenset("""
clang-21 clang++-21 llvm-config-21 clang-22 opt-22 llc-22 llvm-mca-22
llvm-objdump-22 mlir-opt-22 mlir-translate-22 cmake ninja z3
""".split())


def verify_system_tools(root=ROOT):
    """Check recorded executable identity on the actual effective PATH."""
    import re
    import shutil

    data = provenance(root)
    records = data.get("system_tools")
    if not isinstance(records, dict) or set(records) != SYSTEM_TOOLS:
        raise RuntimeError("TOOLCHAIN_DRIFT:INVALID_INVENTORY")
    for name in sorted(SYSTEM_TOOLS):
        record = records[name]
        if not isinstance(record, dict):
            raise RuntimeError("TOOLCHAIN_DRIFT:INVALID_RECORD:" + name)
        expected = record.get("sha256")
        path = shutil.which(name)
        if not path or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise RuntimeError("TOOLCHAIN_DRIFT:MISSING_OR_INVALID:" + name)
        try:
            resolved = Path(path).resolve(strict=True)
            if str(resolved) != record.get("path") or digest(resolved) != expected:
                raise RuntimeError("TOOLCHAIN_DRIFT:IDENTITY:" + name)
        except OSError as exc:
            raise RuntimeError("TOOLCHAIN_DRIFT:UNREADABLE:" + name) from exc
    return {"verdict": "PASS", "tools_checked": len(records)}
