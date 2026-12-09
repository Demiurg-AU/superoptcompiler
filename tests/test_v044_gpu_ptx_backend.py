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

def test_cli_compile_gpu_ptx_command(tmp_path):
    import json
    import subprocess
    import sys

    out_ptx = tmp_path / "gemm_sm89.ptx"
    proc = subprocess.run(
        [
            sys.executable, "-m", "runtime.cli", "compile-gpu",
            "--kernel", "my_custom_gemm", "--sm", "sm_89",
            "--block-x", "32", "--block-y", "8",
            "-o", str(out_ptx),
        ],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["sm_arch"] == "sm_89"
    assert res["z3_proof"]["gpu_oob_free"] is True
    assert res["z3_proof"]["gpu_write_race_free"] is True
    assert out_ptx.is_file()
    assert ".visible .entry my_custom_gemm" in out_ptx.read_text()
    cert = json.loads((tmp_path / "gemm_sm89.ptx.cert.json").read_text())
    assert cert["output_ptx_sha256"] == res["output_ptx_sha256"]

def test_cuda_driver_api_wrapper_generation_and_syntax(tmp_path):
    import json
    import subprocess
    import sys

    out_ptx = tmp_path / "gemm_driver.ptx"
    proc = subprocess.run(
        [
            sys.executable, "-m", "runtime.cli", "compile-gpu",
            "--kernel", "superopt_gpu_gemm_f32", "--sm", "sm_86",
            "--block-x", "16", "--block-y", "16",
            "-o", str(out_ptx),
        ],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    hdr_path = tmp_path / "gemm_driver.h"
    drv_path = tmp_path / "gemm_driver.driver.c"
    assert hdr_path.is_file() and drv_path.is_file()
    assert res["cuda_driver_source"] == str(drv_path)

    drv_txt = drv_path.read_text()
    assert "cuModuleLoadData(&mod, ptx_image)" in drv_txt
    assert "cuModuleGetFunction(&fn, mod, \"superopt_gpu_gemm_f32\")" in drv_txt
    assert "cuLaunchKernel(" in drv_txt

    # Syntax-check generated C wrapper with clang-22 against a minimal mock cuda.h
    mock_inc = tmp_path / "mock_cuda"
    mock_inc.mkdir()
    (mock_inc / "cuda.h").write_text(
        "#pragma once\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "typedef int CUresult;\n"
        "typedef uint64_t CUdeviceptr;\n"
        "typedef struct CUmod_st *CUmodule;\n"
        "typedef struct CUfunc_st *CUfunction;\n"
        "typedef struct CUstream_st *CUstream;\n"
        "#define CUDA_SUCCESS 0\n"
        "#define CUDA_ERROR_INVALID_VALUE 1\n"
        "CUresult cuModuleLoadData(CUmodule *module, const void *image);\n"
        "CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);\n"
        "CUresult cuModuleUnload(CUmodule hmod);\n"
        "CUresult cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz, unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra);\n"
        "CUresult cuStreamSynchronize(CUstream hStream);\n"
    )
    subprocess.run(
        ["clang-22", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", f"-I{mock_inc}", f"-I{tmp_path}", str(drv_path)],
        check=True,
    )
