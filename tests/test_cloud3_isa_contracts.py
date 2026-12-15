"""C-26: actual ISA contracts of the 30 generators under LLVM 22 (derived from LLVM's own TableGen predicates).

Evidence checks run anywhere; the decode controls need llvm-mc-22 / llvm-objdump-22 (CI installs LLVM 22 from
apt.llvm.org). Absence of those tools is a FAILURE, not a skip."""
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "portability"))
import isa_requirements as I  # noqa: E402

WIT = ROOT / "scripts/portability/witness/isa_requirements_llvm22.json"
PRED_GZ = ROOT / "evidence/portability/CLOUD3/C-26/raw/x86-predicates-llvm22.1.8.tsv.gz"


def _bin() -> Path:
    for d in (os.environ.get("C26_LLVM22_BIN"), os.environ.get("LLVM22_BIN"), "/opt/llvm22-shim", "/usr/bin", "/usr/lib/llvm-22/bin"):
        if d and (Path(d) / "llvm-mc-22").exists() and (Path(d) / "llvm-objdump-22").exists():
            return Path(d)
    w = shutil.which("llvm-mc-22")
    assert w, "llvm-mc-22 missing (LLVM 22 tools required; not a skip)"
    return Path(w).parent


@pytest.fixture(scope="module")
def preds(tmp_path_factory):
    t = tmp_path_factory.mktemp("p") / "preds.tsv"
    t.write_bytes(gzip.decompress(PRED_GZ.read_bytes()))
    return I.load_predicates(t)


def _obj(tmp_path, asm: str) -> Path:
    s = tmp_path / "a.s"
    s.write_text(asm)
    o = tmp_path / "a.o"
    subprocess.run([str(_bin() / "llvm-mc-22"), "-triple=x86_64", "-filetype=obj", str(s), "-o", str(o)], check=True)
    return o


def test_witness_covers_all_30_generators_completely():
    w = json.loads(WIT.read_text())
    assert len(w["rows"]) == 30
    for k, r in w["rows"].items():
        assert "error" not in r, k
        assert r["unmapped_predicates"] == [] and r["opcodes_without_tablegen_record"] == [], k
        assert r["required_features"], k
        for label in ("source_mlir", "optimized_ir", "machine_code"):
            assert r[label].get("sha256") or r[label].get("so_sha256"), (k, label)


def test_negative_control_vnni_and_bf16_instructions_are_detected(tmp_path, preds):
    o = _obj(tmp_path, "vpdpbusd %zmm2, %zmm1, %zmm0\n{vex} vpdpbusd %ymm2, %ymm1, %ymm0\n"
                       "vdpbf16ps %zmm2, %zmm1, %zmm0\nvfmadd231ps %ymm2, %ymm1, %ymm0\n")
    req = I.requirements_of_object(o, preds, _bin())
    # TableGen lists the direct predicate only (HasVNNI, not the implied HasAVX512)
    assert {"avx512_vnni", "avx_vnni", "avx512_bf16", "fma"} <= req


def test_ymm_vpmaddwd_needs_avx2_not_avx512bw(tmp_path, preds):
    # the C-18 name pattern called every vpmaddwd 'AVX512BW'; the encoding decides
    assert "avx512bw" not in I.requirements_of_object(_obj(tmp_path, "vpmaddwd %ymm2, %ymm1, %ymm0\n"), preds, _bin())
    assert "avx512bw" in I.requirements_of_object(_obj(tmp_path, "vpmaddwd %zmm2, %zmm1, %zmm0\n"), preds, _bin())


def test_policy_and_negative_predicates_are_not_requirements_and_unknown_ones_are_reported():
    f, u = I.requirement(["HasAVX512", "NoVLX", "In64BitMode", "PreferLegacySetCC", "HasSomethingNew"])
    assert f == {"avx512f"} and u == {"HasSomethingNew"}


def test_negative_control_gate_refuses_when_a_feature_is_removed_from_the_host():
    w = json.loads(WIT.read_text())
    req = set(w["rows"]["conv2d.so"]["required_features"])
    host = I.host_flags()
    assert I.gate(req, host | req)["allowed"]
    victim = sorted(req)[0]
    g = I.gate(req, (host | req) - {victim})
    assert not g["allowed"] and g["missing"] == [victim] and g["evidence_class"].startswith("NOT_TESTED")


def test_negative_control_kernel_needing_a_missing_feature_is_never_run():
    calls = []
    r = I.run_if_supported({"avx512_vnni"}, {"avx512f"}, lambda: calls.append(1))
    assert calls == [] and r["result"] is None and r["missing"] == ["avx512_vnni"]
    r = I.run_if_supported({"avx512f"}, {"avx512f"}, lambda: calls.append(1) or "ran")
    assert calls == [1] and r["result"] == "ran"


def test_vnni_bf16_fma_cases_are_recorded_with_their_decision():
    w = json.loads(WIT.read_text())
    d = w["vnni_bf16_fma"]
    assert set(d) >= {"vnni_int8.so", "bf16_gemm.so", "FMA"}
    for v in d.values():
        assert v["decision"] in ("KEEP_ALTERNATIVE_CORRECT_CAPABILITY_CONTRACT", "OPEN")
    for k in ("vnni_int8.so", "bf16_gemm.so"):
        assert "avx512_vnni" not in w["rows"][k]["required_features"]
        assert "avx512_bf16" not in w["rows"][k]["required_features"]
    assert all(r["isa_families_c18"]["FMA"] == 0 for r in w["rows"].values())
