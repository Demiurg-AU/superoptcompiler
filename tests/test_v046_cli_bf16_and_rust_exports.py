import ctypes
import json
import shutil
import subprocess
import sys
import numpy as np
from frontend.bf16_avx512 import bf16_u16_to_float32, float32_to_bf16_u16

def test_optimize_c_autodetect_bf16_gemm(tmp_path):
    c_src = """
    #include <stdint.h>
    void bf16_matmul_c(const uint16_t * restrict A, const uint16_t * restrict B, float * restrict C,
                       int M, int N, int K, float alpha, float beta) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += (float)A[i * K + k] * (float)B[k * N + j];
                }
                C[i * N + j] = alpha * acc + beta * C[i * N + j];
            }
        }
    }
    """
    cf = tmp_path / "bf16.c"
    cf.write_text(c_src)
    so = tmp_path / "bf16_optc.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(cf), "--func", "bf16_matmul_c", "-o", str(so)],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["verdict"] == "PASS"
    assert res["z3_proof"]["bf16_to_f32_exact_embedding"] is True

    lib = ctypes.CDLL(str(so))
    fn = lib.bf16_matmul_c
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]

    rng = np.random.default_rng(4601)
    M, N, K = 19, 25, 31
    A_bf16 = float32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(M, K)).astype(np.float32))
    B_bf16 = float32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(K, N)).astype(np.float32))
    C0 = rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float32)
    C_out = C0.copy()
    fn(A_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), B_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), C_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), M, N, K, 2.0, 0.5)
    expected = 2.0 * (bf16_u16_to_float32(A_bf16) @ bf16_u16_to_float32(B_bf16)) + 0.5 * C0
    np.testing.assert_allclose(C_out, expected, rtol=1e-5, atol=1e-5)

def test_cli_compile_bf16_attention_and_gpu_rust_crates(tmp_path):
    bf16_so = tmp_path / "bf16_cli.so"
    bf16_crate = tmp_path / "rust_bf16"
    p1 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-bf16", "--func", "bf16_kernel_rs", "-o", str(bf16_so), "--rust-crate-dir", str(bf16_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p1.stdout)["rust_crate"]["verdict"] == "PASS"

    attn_so = tmp_path / "attn_cli.so"
    attn_crate = tmp_path / "rust_attn"
    p2 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-attention", "--func", "mha_kernel_rs", "-o", str(attn_so), "--rust-crate-dir", str(attn_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p2.stdout)["rust_crate"]["verdict"] == "PASS"

    gpu_ptx = tmp_path / "gpu_cli.ptx"
    gpu_crate = tmp_path / "rust_gpu"
    p3 = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "compile-gpu", "--kernel", "gpu_gemm_rs", "--sm", "sm_89", "-o", str(gpu_ptx), "--rust-crate-dir", str(gpu_crate)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(p3.stdout)["rust_crate"]["verdict"] == "PASS"

    if shutil.which("cargo"):
        lib_rs = attn_crate / "src" / "lib.rs"
        lib_rs.write_text(
            lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_mha_execution() {\n"
            + "        let q = vec![1.0f64; 2 * 4 * 8];\n"
            + "        let k = vec![0.5f64; 2 * 4 * 8];\n"
            + "        let v = vec![2.0f64; 2 * 4 * 8];\n"
            + "        let mut o = vec![0.0f64; 2 * 4 * 8];\n"
            + "        invoke_verified(&q, &k, &v, &mut o, 2, 4, 8, 0.25).unwrap();\n"
            + "        assert!((o[0] - 2.0).abs() < 1e-12);\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(attn_crate), check=True, capture_output=True, text=True)

        gpu_lib_rs = gpu_crate / "src" / "lib.rs"
        gpu_lib_rs.write_text(
            gpu_lib_rs.read_text()
            + "\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_rust_gpu_ptx_embed() {\n"
            + "        assert!(PTX_SOURCE.contains(\".visible .entry gpu_gemm_rs\"));\n"
            + "        assert_eq!(compute_grid_dim(33, 65).unwrap(), (5, 3, 1));\n"
            + "    }\n}\n"
        )
        subprocess.run(["cargo", "test"], cwd=str(gpu_crate), check=True, capture_output=True, text=True)
