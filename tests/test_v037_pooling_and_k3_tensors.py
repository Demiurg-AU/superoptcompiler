import ctypes
import json
import subprocess
import sys
import numpy as np

from frontend.c_extractor import detect_c_tensor_kernel
from frontend.gemm_avx512 import MemRef2D, descriptor2d
from frontend.tensor_kernels_avx512 import (
    build_verified_pool2d_avx512,
    build_verified_transpose_2d_avx512,
    prove_pool2d_f64,
    prove_transpose_2d,
)

def test_z3_8x8_transpose_and_pool2d_proofs():
    pt = prove_transpose_2d(bm=32, bn=32)
    assert pt["verdict"] == "PASS"
    assert pt["register_tile"] == "8x8_ZMM"

    pmax = prove_pool2d_f64(mode="max")
    assert pmax["verdict"] == "PASS"
    assert pmax["ieee754_bit_exact"] is True

    pavg = prove_pool2d_f64(mode="avg")
    assert pavg["verdict"] == "PASS"
    assert pavg["bounds_safe"] is True

def test_8x8_avx512_transpose_with_tails(tmp_path):
    M, N = 75, 93
    proof, so = build_verified_transpose_2d_avx512(tmp_path, bm=32, bn=32)
    assert proof["verdict"] == "PASS"
    rng = np.random.default_rng(101)
    A = rng.uniform(-50.0, 50.0, size=(M, N)).astype(np.float64)
    B = np.zeros((N, M), dtype=np.float64)
    lib = ctypes.CDLL(str(so))
    fn = lib._mlir_ciface_transpose_kernel
    fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D)]
    fn.restype = None
    mA, mB = descriptor2d(A), descriptor2d(B)
    fn(ctypes.byref(mA), ctypes.byref(mB))
    np.testing.assert_array_equal(B, A.T)

def test_maxpool2d_and_avgpool2d_stride1_and_stride2(tmp_path):
    rng = np.random.default_rng(202)
    Hin, Win, Kh, Kw = 23, 31, 3, 3
    Img = rng.uniform(-5.0, 5.0, size=(Hin, Win)).astype(np.float64)

    for mode in ("max", "avg"):
        proof, so = build_verified_pool2d_avx512(tmp_path / mode, mode=mode)
        assert proof["verdict"] == "PASS"
        lib = ctypes.CDLL(str(so))
        fn = getattr(lib, f"_mlir_ciface_{mode}pool2d_kernel")
        fn.argtypes = [ctypes.POINTER(MemRef2D), ctypes.POINTER(MemRef2D), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        fn.restype = None

        for stride in (1, 2):
            Hout = (Hin - Kh) // stride + 1
            Wout = (Win - Kw) // stride + 1
            Out = np.zeros((Hout, Wout), dtype=np.float64)
            mIn, mOut = descriptor2d(Img), descriptor2d(Out)
            fn(ctypes.byref(mIn), ctypes.byref(mOut), Kh, Kw, stride)

            expected = np.zeros((Hout, Wout), dtype=np.float64)
            for oh in range(Hout):
                for ow in range(Wout):
                    win = Img[oh * stride : oh * stride + Kh, ow * stride : ow * stride + Kw]
                    expected[oh, ow] = np.max(win) if mode == "max" else np.mean(win)
            np.testing.assert_allclose(Out, expected, rtol=1e-12, atol=1e-12)

def test_k3_self_learning_transpose_and_conv2d_cli(tmp_path):
    c_src = """
    void maxpool_c(const double * restrict In, double * restrict Out, int Hout, int Wout, int Kh, int Kw) {
        for (int oh = 0; oh < Hout; ++oh)
            for (int ow = 0; ow < Wout; ++ow)
                for (int kh = 0; kh < Kh; ++kh)
                    for (int kw = 0; kw < Kw; ++kw)
                        if (In[oh + kh] > Out[oh]) Out[oh] = In[oh + kh];
    }
    """
    det = detect_c_tensor_kernel(c_src, "maxpool_c")
    assert det is not None and det["kernel_kind"] == "maxpool2d"

    store_tr = tmp_path / "k3_tr.jsonl"
    p_tr = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "self-learn", "--kernel", "transpose", "--M", "64", "--N", "64", "--store", str(store_tr)],
        capture_output=True, text=True, check=True,
    )
    out_tr = json.loads(p_tr.stdout)
    assert out_tr["verdict"] == "PASS"
    assert out_tr["selected_policy"]["kernel_kind"] == "transpose_2d"

    store_cv = tmp_path / "k3_cv.jsonl"
    p_cv = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "self-learn", "--kernel", "conv2d", "--M", "32", "--N", "32", "--store", str(store_cv)],
        capture_output=True, text=True, check=True,
    )
    out_cv = json.loads(p_cv.stdout)
    assert out_cv["verdict"] == "PASS"
    assert out_cv["selected_policy"]["kernel_kind"] == "conv2d"
