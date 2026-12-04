import hashlib
import json
import pathlib

from runtime.cpu_contract import require_cpu

ROOT = pathlib.Path(
    __file__
).resolve().parents[1]

SOURCE = (
    ROOT/"evidence/core-v013-MD3h2Zfb"
)

AUDIT = (
    ROOT/"evidence/core-v0131-zLlNfMkl"
)

POLICY_SHA256 = "850bf0cf49694b75f4ed27a86df7a25f9610c80a61d3ba3cde9ed638fad4d24e"

BACKENDS = {
    "llvm_baseline",
    "superopt_auto",
    "superopt_explicit",
}

BASELINE_SHA256 = (
    "53c86e1eefda7bd2bb12f6d1a18a48f57542d9d627b87948ea85ab7839726483"
)


def sha(path):

    return hashlib.sha256(
        pathlib.Path(path).read_bytes()
    ).hexdigest()


def select_backend(size):

    if type(size) is not int or size < 0:
        raise ValueError("INVALID_SIZE")

    require_cpu()

    path = AUDIT/"dispatch-policy.json"

    if sha(path) != POLICY_SHA256:
        raise RuntimeError(
            "DISPATCH_POLICY_INTEGRITY_FAILURE"
        )

    policy = json.loads(
        path.read_text()
    )

    if (
        policy["default_backend"]
        != "llvm_baseline"
    ):
        raise RuntimeError(
            "INVALID_DEFAULT_BACKEND"
        )

    selected = "llvm_baseline"

    expected_hash = BASELINE_SHA256

    reason = "SAFE_BASELINE_FALLBACK"

    for entry in policy["entries"]:

        if entry["size"] != size:
            continue

        selected = entry["selected_backend"]

        expected_hash = entry["binary_sha256"]

        reason = entry["reason"]

        break

    if selected not in BACKENDS:
        raise RuntimeError(
            "UNKNOWN_BACKEND"
        )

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
    )

    invoke()

    return decision
