import json
import subprocess
import sys
from backend.cuda_tensor_core_ptx import prove_tensor_core_mma_invariants

def test_z3_and_cli_cuda_tensor_core_mma_ptx(tmp_path):
    p = prove_tensor_core_mma_invariants(16, 8, 16, sm_arch="sm_86")
    assert p["verdict"] == "PASS"
    assert p["shared_memory_within_48kb_limit"] is True
    assert p["independent_verification"]["verdict"] == "PASS"

    out_ptx = tmp_path / "mma_sm86.ptx"
    out_cert = tmp_path / "mma_sm86.ptx.cert.json"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-gpu-mma", "--arch", "sm_86", "--func", "tc_mma_kernel", "-o", str(out_ptx), "--cert", str(out_cert)],
        check=True, capture_output=True, text=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    ptx_txt = out_ptx.read_text()
    assert ".shared .align 16 .b8 smem_a[768];" in ptx_txt
    assert "bar.sync 0;" in ptx_txt
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx_txt

    p_ver = subprocess.run([sys.executable, "-m", "runtime.cli", "verify-smt2", str(out_cert)], check=True, capture_output=True, text=True)
    assert json.loads(p_ver.stdout)["verdict"] == "PASS"
