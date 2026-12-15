"""C-15: kernel certificates bound to everything a certified result depends on, with verification.

A certificate records: source, LLVM IR and machine-code sha256, compile flags, toolchain identity, hardware
profile, numeric contract, domain, math-library conditions and the bytes of every characterization file used.
verify_certificate() recomputes each item; any difference makes the certificate STALE, a host that cannot run the
profile makes it INCOMPATIBLE_ENVIRONMENT. Persisted certificates (cert.json) are written atomically and carry
their own digest; a corrupted or edited one is refused."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

CERT_VERSION = "C-15/1"
_CHAR_KINDS = {"silu": ("silu",), "fused_swiglu": ("fused_swiglu",), "softmax": ("expf_rel_rig",)}   # C-16


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    """Unique temporary file in the same directory, fsync, rename: readers see the old or the new file whole."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def emit_ir(clang: str, source: str, flags: list[str]) -> str:
    """LLVM IR of the kernel with the same flags as the library (records what the optimizer produced)."""
    with tempfile.TemporaryDirectory(prefix="superopt-ir-") as td:
        c, ll = Path(td) / "k.c", Path(td) / "k.ll"
        c.write_text(source)
        subprocess.run([clang, *flags, "-fPIC", "-S", "-emit-llvm", str(c), "-o", str(ll)], check=True,
                       capture_output=True, text=True)
        text = ll.read_text()
    # the module header names the temporary source file; it is not part of the code
    return "\n".join(l for l in text.splitlines() if not l.startswith(("; ModuleID", "source_filename")))


def characterization_files(op: str) -> dict:
    """sha256 of every characterization file of THIS machine that a derivation for `op` may read."""
    from runtime import numeric_characterization as ch
    kinds = _CHAR_KINDS.get(op, ())
    if not kinds:
        return {}
    key = ch.conditions_key()
    out = {}
    for f in sorted(ch.DATA.glob(f"*-{key}.json")):
        if any(f.name.startswith(k + "-") for k in kinds):
            out[f.name] = sha256_bytes(f.read_bytes())
    return out


def math_conditions(op: str) -> dict:
    from runtime import numeric_characterization as ch
    c = ch.machine_conditions()
    return {k: c.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy")} if op in _CHAR_KINDS else {}


def hw_digest(hw) -> str:
    return sha256_bytes(json.dumps(hw.to_json(), sort_keys=True).encode())


def _domain(spec) -> dict:
    from runtime.universal_kernel import CERT_DOMAIN
    key = "matmul_2d" if spec.op == "matmul_2d" else "rope" if spec.op == "rope" else "elementwise"
    return {"cert_domain": CERT_DOMAIN[key], "metadata": dict(spec.metadata or {}), "shape": list(spec.shape),
            "dtype": spec.dtype}


def build(kernel, *, source: str, ir: str, flags: list[str], clang: dict, hw, tc_mode: str) -> dict:
    from runtime.universal_dispatch import _PROFILE_REQUIREMENTS
    arch, isa = _PROFILE_REQUIREMENTS[kernel.profile]
    body = {
        "version": CERT_VERSION, "op": kernel.spec.op, "symbol": kernel.symbol, "profile": kernel.profile,
        "source_sha256": sha256_bytes(source.encode()), "ir_sha256": sha256_bytes(ir.encode()),
        "machine_code_sha256": kernel.so_sha256, "flags": list(flags),
        "toolchain": {"clang_sha256": clang.get("sha256"), "clang_banner": clang.get("version_banner"), "mode": tc_mode},
        "hardware": {"digest": hw_digest(hw) if hw is not None else None, "arch": arch, "required_isa": sorted(isa)},
        "contract": dataclasses.asdict(kernel.certified_contract) | {"cross_backends": sorted(kernel.certified_contract.cross_backends)},
        "domain": _domain(kernel.spec),
        "math_library": math_conditions(kernel.spec.op),
        "characterization_files": characterization_files(kernel.spec.op) if kernel.derivation else {},
        "derivation_theorem": (kernel.derivation or {}).get("theorem"),
    }
    return body | {"cert_sha256": sha256_bytes(json.dumps(body, sort_keys=True, default=str).encode())}


def verify(kernel, hw=None) -> dict:
    """VALID | STALE (with every changed field) | INCOMPATIBLE_ENVIRONMENT."""
    from runtime.hw.discovery import discover
    from runtime.toolchain_contract import evaluate_toolchain_contract, toolchain_mode
    from runtime.universal_dispatch import host_can_execute
    from runtime.universal_kernel import _target_flags_for_profile, emit_portable_c_kernel
    c = kernel.certificate
    if not c:
        return {"status": "STALE", "mismatch": ["NO_CERTIFICATE"]}
    body = {k: v for k, v in c.items() if k != "cert_sha256"}
    bad = []
    if sha256_bytes(json.dumps(body, sort_keys=True, default=str).encode()) != c.get("cert_sha256"):
        bad.append("cert_sha256")
    source = emit_portable_c_kernel(kernel.spec, symbol=kernel.symbol)
    if sha256_bytes(source.encode()) != c["source_sha256"]:
        bad.append("source_sha256")
    flags = _target_flags_for_profile(kernel.profile)
    if flags != c["flags"]:
        bad.append("flags")
    tc = evaluate_toolchain_contract(mode=toolchain_mode())
    clang = tc["tools"]["clang"]
    if clang.get("sha256") != c["toolchain"]["clang_sha256"]:
        bad.append("toolchain.clang_sha256")
    elif "source_sha256" not in bad and "flags" not in bad:
        if sha256_bytes(emit_ir(clang["resolved_path"], source, flags).encode()) != c["ir_sha256"]:
            bad.append("ir_sha256")
    p = Path(kernel.so_path)
    if not p.exists() or sha256_bytes(p.read_bytes()) != c["machine_code_sha256"] or kernel.so_sha256 != c["machine_code_sha256"]:
        bad.append("machine_code_sha256")
    if dataclasses.asdict(kernel.certified_contract) | {"cross_backends": sorted(kernel.certified_contract.cross_backends)} != c["contract"]:
        bad.append("contract")
    if _domain(kernel.spec) != c["domain"]:
        bad.append("domain")
    if math_conditions(kernel.spec.op) != c["math_library"]:
        bad.append("math_library")
    if c["characterization_files"] and characterization_files(kernel.spec.op) != c["characterization_files"]:
        bad.append("characterization_files")
    hw = hw if hw is not None else discover()
    ok, why = host_can_execute(kernel.profile, hw)
    if not ok:
        return {"status": "INCOMPATIBLE_ENVIRONMENT", "mismatch": bad + [f"host:{';'.join(why)}"]}
    if c["hardware"]["digest"] and hw_digest(hw) != c["hardware"]["digest"]:
        bad.append("hardware.digest")
    return {"status": "VALID" if not bad else "STALE", "mismatch": bad}


def save(kernel, directory: Path) -> Path:
    path = Path(directory) / "cert.json"
    rec = {"certificate": kernel.certificate, "spec": dataclasses.asdict(kernel.spec) | {
        "contract": dataclasses.asdict(kernel.spec.contract) | {"cross_backends": sorted(kernel.spec.contract.cross_backends)}},
        "so_file": Path(kernel.so_path).name, "derivation": kernel.derivation, "empirical": kernel.empirical,
        "isa_markers": kernel.isa_markers, "toolchain_mode": kernel.toolchain_mode, "research": kernel.research}
    atomic_write(path, json.dumps(rec, sort_keys=True, default=str, indent=1).encode())
    return path


def load_certified_kernel(directory: Path, hw=None):
    """Re-use a persisted kernel only through a VALID certificate; anything else is refused."""
    from runtime.hw.contracts import Contract
    from runtime.universal_kernel import CompiledUniversalKernel, ComputeKernelSpec
    path = Path(directory) / "cert.json"
    try:
        rec = json.loads(path.read_text())
        c = rec["certificate"]
        sc = rec["spec"]
        con = sc.pop("contract")
        con["cross_backends"] = frozenset(con.get("cross_backends") or ())
        spec = ComputeKernelSpec(**{**sc, "shape": tuple(sc["shape"]), "contract": Contract(**con)})
        cc = dict(c["contract"])
        cc["cross_backends"] = frozenset(cc.get("cross_backends") or ())
        k = CompiledUniversalKernel(spec=spec, profile=c["profile"], symbol=c["symbol"],
                                    so_path=Path(directory) / rec["so_file"], so_sha256=c["machine_code_sha256"],
                                    certified_contract=Contract(**cc), isa_markers=rec["isa_markers"],
                                    derivation=rec["derivation"], empirical=rec["empirical"],
                                    toolchain_mode=rec["toolchain_mode"], research=rec["research"], certificate=c)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"CERTIFICATE_CORRUPT:{type(e).__name__}:{str(e)[:120]}") from None
    v = verify(k, hw)
    if v["status"] != "VALID":
        raise RuntimeError(f"CERTIFICATE_{v['status']}:{','.join(v['mismatch'])}")
    return k
