"""One version and generated, package-local provenance (trusted local distribution)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.18.3"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
