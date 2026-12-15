"""One version and generated, package-local provenance (trusted local distribution)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.5.0"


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


def distribution_manifest_path(root=ROOT):
    """C-24-A: the ONE selector of the distribution manifest, for every runtime consumer.

    SUPEROPT_DISTRIBUTION_MANIFEST (explicit path, must exist; applies to this installation's ROOT only)
    > DISTRIBUTION-<VERSION>.json > DISTRIBUTION.json.
    Selecting a file never relaxes a check: its version must still equal VERSION (provenance()) and every digest
    and path is still verified by the consumers."""
    import os
    override = os.environ.get("SUPEROPT_DISTRIBUTION_MANIFEST")
    # C-29: the override names the manifest of THIS installation (ROOT); a different distribution tree passed as
    # root (another installation, a test fixture) keeps its own manifest
    if override and Path(root).resolve() == ROOT.resolve():
        p = Path(override)
        if not p.is_file():
            raise RuntimeError("DISTRIBUTION_MANIFEST_OVERRIDE_MISSING:" + override)
        return p
    versioned = Path(root) / f"DISTRIBUTION-{VERSION}.json"
    return versioned if versioned.is_file() else Path(root) / "DISTRIBUTION.json"


def provenance(root=ROOT):
    data = json.loads(distribution_manifest_path(root).read_text())
    if data.get("version") != VERSION:
        raise RuntimeError("DISTRIBUTION_VERSION_MISMATCH")
    return data


def _checked_map(function, items, workers):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("INVALID_HASH_WORKERS")
    if workers == 1:
        return list(map(function, items))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


def _asset_requests(root, data):
    files = {
        "toolchain/alive-tv": data["alive2_sha256"],
        "engine/egraph/target/release/superopt-egraph": data["egraph_sha256"],
        "runtime/assets/dispatch-policy.json": data["dispatch_policy_sha256"],
        "runtime/assets/llvm_baseline/kernel.so": data["baseline_sha256"],
    }
    return [(root / name, expected, "ASSET_INTEGRITY_FAILURE:" + name, None)
            for name, expected in files.items()]


def _hash_request(request):
    path, expected, failure, tool = request
    try:
        result = digest(path)
    except OSError as exc:
        if tool is not None:
            raise RuntimeError("TOOLCHAIN_DRIFT:UNREADABLE:" + tool) from exc
        raise
    if failure is not None and result != expected:
        raise RuntimeError(failure)
    return result


def verify_assets(root=ROOT, *, workers=1):
    data = provenance(root)
    _checked_map(_hash_request, _asset_requests(root, data), workers)
    return data


SYSTEM_TOOLS = frozenset("""
clang-21 clang++-21 llvm-config-21 clang-22 opt-22 llc-22 llvm-mca-22
llvm-objdump-22 mlir-opt-22 mlir-translate-22 cmake ninja z3
""".split())


def _system_tool_requests(data):
    """Resolve every recorded executable using the effective PATH, not its stored path."""
    import re
    import shutil

    records = data.get("system_tools")
    if not isinstance(records, dict) or set(records) != SYSTEM_TOOLS:
        raise RuntimeError("TOOLCHAIN_DRIFT:INVALID_INVENTORY")
    requests = []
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
        except OSError as exc:
            raise RuntimeError("TOOLCHAIN_DRIFT:UNREADABLE:" + name) from exc
        if str(resolved) != record.get("path"):
            raise RuntimeError("TOOLCHAIN_DRIFT:IDENTITY:" + name)
        requests.append((resolved, expected, "TOOLCHAIN_DRIFT:IDENTITY:" + name, name))
    return requests


def verify_system_tools(root=ROOT, *, workers=1):
    """Check recorded executable identity on the actual effective PATH."""
    data = provenance(root)
    requests = _system_tool_requests(data)
    _checked_map(_hash_request, requests, workers)
    # Detect persistent resolution or manifest drift during the scan.
    if provenance(root) != data or _system_tool_requests(data) != requests:
        raise RuntimeError("TOOLCHAIN_DRIFT:INVENTORY_CHANGED_DURING_SCAN")
    return {"verdict": "PASS", "tools_checked": len(requests)}


def _unified_hash_requests(requests, workers):
    """One pool, large files first, original output order. No digest memoization.

    File size is only a scheduling hint; each request reads all bytes again.
    Separate paths (even equal contents) are never treated as equivalent.
    """
    def size(index):
        try:
            return Path(requests[index][0]).stat().st_size
        except OSError:
            # The actual hash request must still run and fail closed.
            return 0
    order = sorted(range(len(requests)), key=size, reverse=True)
    values = _checked_map(lambda index: _hash_request(requests[index]), order, workers)
    result = [None] * len(requests)
    for index, value in zip(order, values):
        result[index] = value
    return result
