import hashlib
import json
import pathlib

from runtime.cpu_contract import require_cpu

ROOT = pathlib.Path(
    __file__
).resolve().parents[1]

SOURCE = ROOT / "runtime/assets"
AUDIT = SOURCE
from runtime.build_info import provenance


def sha(path):

    return hashlib.sha256(
        pathlib.Path(path).read_bytes()
    ).hexdigest()


def select_backend(size):

    if type(size) is not int or size < 0:
        raise ValueError("INVALID_SIZE")

    require_cpu()

    path = AUDIT/"dispatch-policy.json"

    metadata = provenance(ROOT)

    policy_bytes = path.read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != metadata["dispatch_policy_sha256"]:
        raise RuntimeError(
            "DISPATCH_POLICY_INTEGRITY_FAILURE"
        )

    policy = json.loads(
        policy_bytes
    )

    if (
        policy["default_backend"]
        != "llvm_baseline"
    ):
        raise RuntimeError(
            "INVALID_DEFAULT_BACKEND"
        )

    # New binaries have no inherited performance claims. Always use baseline.
    if policy.get("entries") != [] or policy.get("scope") != "polynomial_i32_v013":
        raise RuntimeError("UNSUPPORTED_DISPATCH_POLICY")
    selected = "llvm_baseline"
    expected_hash = metadata["baseline_sha256"]
    if policy.get("default_binary_sha256") != expected_hash:
        raise RuntimeError("POLICY_BINARY_BINDING_FAILURE")
    reason = "SAFE_BASELINE_FALLBACK"

    binary = SOURCE/selected/"kernel.so"

    if sha(binary) != expected_hash:
        raise RuntimeError(
            "BACKEND_INTEGRITY_FAILURE"
        )

    return {
        "scope":"polynomial_i32_v013",
        "size":size,
        "backend":selected,
        "binary":str(binary),
        "sha256":expected_hash,
        "reason":reason,
    }


def execute_polynomial(inputs,output):

    from frontend.vector_i32 import prepare

    decision = select_backend(
        len(output)
    )

    invoke = prepare(
        decision["binary"],
        inputs,
        output,
        expected_sha256=decision["sha256"],
    )

    invoke()

    return decision
