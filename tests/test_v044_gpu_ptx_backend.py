import pytest
from backend.gpu_ptx_backend import build_verified_gpu_ptx_gemm, prove_gpu_grid_memory_safety

def test_z3_gpu_grid_memory_safety_and_block_limit():
    p = prove_gpu_grid_memory_safety(block_x=16, block_y=16)
    assert p["verdict"] == "PASS"
    assert p["gpu_oob_free"] is True
    assert p["gpu_write_race_free"] is True
    with pytest.raises(ValueError, match="INVALID_CUDA_BLOCK_DIM"):
        prove_gpu_grid_memory_safety(block_x=64, block_y=32)

def test_build_verified_nvidia_ptx_kernel_via_llc22(tmp_path):
    proof, ptx_file = build_verified_gpu_ptx_gemm(tmp_path, kernel_name="superopt_gpu_gemm_f32", sm_arch="sm_80")
    assert proof["verdict"] == "PASS"
    assert ptx_file.is_file()
    ptx_txt = ptx_file.read_text()
    assert ".visible .entry superopt_gpu_gemm_f32" in ptx_txt
    assert "%ctaid.x" in ptx_txt and "%tid.x" in ptx_txt
    assert "fma.rn.f32" in ptx_txt or "mul.rn.f32" in ptx_txt
