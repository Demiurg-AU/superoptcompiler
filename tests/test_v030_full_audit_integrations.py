import ctypes
import json
import subprocess
import sys
import numpy as np
from frontend.multivar import parse_expression, prove
from frontend.gemm_avx512 import MemRef2D, descriptor2d
from optimizer.bridge import optimize_combined
from verifier.known_bits import simplify_known_bits
from runtime.mca import analyze_so_mca

def test_known_bits_integrated_in_optimize_combined():
    params = ("x", "y")
    src = parse_expression("((x & 1) & 2) + y", params)
    opt, trace = optimize_combined(src, params)
    assert opt == ("var", "y")
    assert simplify_known_bits(parse_expression("((x & 1) & 2)", params), width=64) == ("const", 0)
    assert prove(src, opt, params)["verdict"] == "PASS"

    src2 = parse_expression("(x | 255) & 255", params)
    opt2, _ = optimize_combined(src2, params)
    assert opt2 == ("const", 255)
    assert prove(src2, opt2, params)["verdict"] == "PASS"

def test_cli_optimize_gemm_and_mca(tmp_path):
    so_path = tmp_path / "gemm4x16.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-gemm", "--mr", "4", "--nr", "16", "-o", str(so_path)],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["verdict"] == "PASS"
    assert payload["kernel"] == "gemm_avx512"
    assert payload["hardware_mca"]["verdict"] == "PASS"
    assert payload["hardware_mca"]["total_cycles"] > 0

    cert = json.loads((tmp_path / "gemm4x16.so.cert.json").read_text())
    assert cert["z3_proof"]["verdict"] == "PASS"
    assert cert["hardware_mca"]["verdict"] == "PASS"

    lib = ctypes.CDLL(str(so_path))
    fn = lib._mlir_ciface_gemm_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
    fn.restype = None

    rng = np.random.default_rng(42)
    A = rng.integers(0, 100, size=(8, 8), dtype=np.uint64)
    B = rng.integers(0, 100, size=(8, 16), dtype=np.uint64)
    C = np.zeros((8, 16), dtype=np.uint64)
    fn(ctypes.byref(descriptor2d(A)), ctypes.byref(descriptor2d(B)), ctypes.byref(descriptor2d(C)))
    np.testing.assert_array_equal(C, A @ B)

def test_cli_optimize_c_with_knownbits_mba_and_mca(tmp_path):
    c_src = tmp_path / "kernel.c"
    c_src.write_text(
        "#include <stdint.h>\n"
        "void mba_kb(const uint64_t * restrict x, const uint64_t * restrict y, uint64_t * restrict out, int n) {\n"
        "  for (int i = 0; i < n; ++i) {\n"
        "    out[i] = ((x[i] & 1ULL) & 2ULL) + ((x[i] ^ y[i]) + 2ULL * (x[i] & y[i]));\n"
        "  }\n"
        "}\n"
    )
    so_path = tmp_path / "mba_kb.so"
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "optimize-c", str(c_src), "--func", "mba_kb", "-o", str(so_path)],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["verdict"] == "PASS"
    assert payload["hardware_mca"]["verdict"] == "PASS"

    mca = analyze_so_mca(so_path)
    assert mca["verdict"] == "PASS"
    assert mca["ipc"] > 0
