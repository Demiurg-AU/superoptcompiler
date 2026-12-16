"""TASK-04: Artifact-Level Bounded & Basis Translation Validator (verifies compiled .so / LLVM IR against C reference)."""
import ctypes
import pathlib
import subprocess
import tempfile
import numpy as np

def validate_compiled_kernel_against_c(
    c_source: str,
    func_name: str,
    compiled_so: str | pathlib.Path,
    kernel_kind: str,
    dtype: str = "u64",
    generalized: bool = False,
    dim_bits: int = 32,
) -> dict:
    """Verify the actual compiled AVX-512 .so artifact against clang-22 -O0 C reference across boundary & basis shapes."""
    so_path = pathlib.Path(compiled_so)
    if not so_path.is_file():
        raise FileNotFoundError(f"COMPILED_SO_NOT_FOUND: {so_path}")

    with tempfile.TemporaryDirectory(prefix="superopt-ir-tv-") as td:
        td_p = pathlib.Path(td)
        ref_c = td_p / "ref.c"
        ref_so = td_p / "ref.so"
        prefix = "#include <stdint.h>\n#include <math.h>\n" if "stdint.h" not in c_source else ""
        ref_c.write_text(prefix + c_source, encoding="utf-8")
        subprocess.run(
            ["clang-22", "-O0", "-fno-vectorize", "-shared", "-fPIC", str(ref_c), "-o", str(ref_so)],
            check=True,
            capture_output=True,
            text=True,
        )

        lib_ref = ctypes.CDLL(str(ref_so))
        lib_opt = ctypes.CDLL(str(so_path))
        fn_ref = getattr(lib_ref, func_name)
        fn_opt = getattr(lib_opt, func_name)

        rng = np.random.default_rng(20261209)
        shapes_checked = []

        if kernel_kind == "gemm":
            np_dt = {"u64": np.uint64, "f32": np.float32, "f64": np.float64}[dtype]
            c_ptr = ctypes.POINTER({"u64": ctypes.c_uint64, "f32": ctypes.c_float, "f64": ctypes.c_double}[dtype])
            c_scal = {"u64": ctypes.c_uint64, "f32": ctypes.c_float, "f64": ctypes.c_double}[dtype]

            if generalized or dtype in ("f32", "f64"):
                fn_ref.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), c_scal, c_scal]
                fn_opt.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), c_scal, c_scal]
            else:
                fn_ref.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int)]
                fn_opt.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int)]

            # Boundary shapes covering scalar tails, partial ZMM vectors, and full 4x16/4x32 micro-tiles
            for (M, N, K) in [(1, 1, 1), (3, 5, 4), (4, 16, 8), (5, 33, 9), (9, 37, 11), (131, 135, 133)]:
                if dtype == "u64":
                    A = rng.integers(0, 1000, size=(M, K), dtype=np.uint64)
                    B = rng.integers(0, 1000, size=(K, N), dtype=np.uint64)
                    C0 = rng.integers(0, 1000, size=(M, N), dtype=np.uint64) if generalized else np.zeros((M, N), dtype=np.uint64)
                    alpha, beta = 3, 5
                else:
                    A = rng.uniform(-2.0, 2.0, size=(M, K)).astype(np_dt)
                    B = rng.uniform(-2.0, 2.0, size=(K, N)).astype(np_dt)
                    C0 = rng.uniform(-2.0, 2.0, size=(M, N)).astype(np_dt)
                    alpha, beta = (np.float32(1.5), np.float32(-0.5)) if dtype == "f32" else (1.5, -0.5)

                C_ref, C_opt = C0.copy(), C0.copy()
                if generalized or dtype in ("f32", "f64"):
                    fn_ref(A.ctypes.data_as(c_ptr), B.ctypes.data_as(c_ptr), C_ref.ctypes.data_as(c_ptr), M, N, K, alpha, beta)
                    fn_opt(A.ctypes.data_as(c_ptr), B.ctypes.data_as(c_ptr), C_opt.ctypes.data_as(c_ptr), M, N, K, alpha, beta)
                else:
                    fn_ref(A.ctypes.data_as(c_ptr), B.ctypes.data_as(c_ptr), C_ref.ctypes.data_as(c_ptr), M, N, K)
                    fn_opt(A.ctypes.data_as(c_ptr), B.ctypes.data_as(c_ptr), C_opt.ctypes.data_as(c_ptr), M, N, K)

                if dtype == "u64":
                    if not np.array_equal(C_ref, C_opt):
                        return {"verdict": "FAIL", "reason": f"U64_MISMATCH_AT_{M}x{N}x{K}"}
                else:
                    tol = 1e-5 if dtype == "f32" else 1e-12
                    if not np.allclose(C_ref, C_opt, rtol=tol, atol=tol):
                        return {"verdict": "FAIL", "reason": f"FP_MISMATCH_AT_{M}x{N}x{K}"}
                shapes_checked.append([M, N, K])

        elif kernel_kind == "transpose_2d":
            c_ptr = ctypes.POINTER(ctypes.c_double)
            fn_ref.argtypes = [c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int)]
            fn_opt.argtypes = [c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int)]
            for (M, N) in [(1, 1), (7, 9), (8, 8), (17, 35)]:
                A = rng.uniform(-10.0, 10.0, size=(M, N)).astype(np.float64)
                B_ref = np.zeros((N, M), dtype=np.float64)
                B_opt = np.zeros((N, M), dtype=np.float64)
                fn_ref(A.ctypes.data_as(c_ptr), B_ref.ctypes.data_as(c_ptr), M, N)
                fn_opt(A.ctypes.data_as(c_ptr), B_opt.ctypes.data_as(c_ptr), M, N)
                if not np.array_equal(B_ref, B_opt):
                    return {"verdict": "FAIL", "reason": f"TRANSPOSE_MISMATCH_AT_{M}x{N}"}
                shapes_checked.append([M, N])

        elif kernel_kind in ("conv2d", "conv2d_bias_relu"):
            c_ptr = ctypes.POINTER(ctypes.c_double)
            if kernel_kind == "conv2d_bias_relu":
                fn_ref.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), ctypes.c_double]
                fn_opt.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), ctypes.c_double]
            else:
                fn_ref.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int)]
                fn_opt.argtypes = [c_ptr, c_ptr, c_ptr, (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int), (ctypes.c_int64 if dim_bits == 64 else ctypes.c_int)]

            for (Hin, Win, Kh, Kw) in [(3, 3, 3, 3), (5, 11, 3, 3), (12, 19, 3, 3)]:
                Hout, Wout = Hin - Kh + 1, Win - Kw + 1
                Img = rng.uniform(-1.0, 1.0, size=(Hin, Win)).astype(np.float64)
                Ker = rng.uniform(-1.0, 1.0, size=(Kh, Kw)).astype(np.float64)
                O_ref = np.zeros((Hout, Wout), dtype=np.float64)
                O_opt = np.zeros((Hout, Wout), dtype=np.float64)
                if kernel_kind == "conv2d_bias_relu":
                    bias = -0.25
                    fn_ref(Img.ctypes.data_as(c_ptr), Ker.ctypes.data_as(c_ptr), O_ref.ctypes.data_as(c_ptr), Hout, Wout, Win, Kh, Kw, bias)
                    fn_opt(Img.ctypes.data_as(c_ptr), Ker.ctypes.data_as(c_ptr), O_opt.ctypes.data_as(c_ptr), Hout, Wout, Win, Kh, Kw, bias)
                else:
                    fn_ref(Img.ctypes.data_as(c_ptr), Ker.ctypes.data_as(c_ptr), O_ref.ctypes.data_as(c_ptr), Hout, Wout, Win, Kh, Kw)
                    fn_opt(Img.ctypes.data_as(c_ptr), Ker.ctypes.data_as(c_ptr), O_opt.ctypes.data_as(c_ptr), Hout, Wout, Win, Kh, Kw)
                if not np.allclose(O_ref, O_opt, rtol=1e-12, atol=1e-12):
                    return {"verdict": "FAIL", "reason": f"CONV_MISMATCH_AT_{Hin}x{Win}"}
                shapes_checked.append([Hin, Win, Kh, Kw])

    return {
        "verdict": "PASS",
        "validator": "ARTIFACT_BOUNDED_DIFFERENTIAL_TRANSLATION_VALIDATOR",
        "kernel_kind": kernel_kind,
        "boundary_shapes_verified": shapes_checked,
    }


def verify_llvm_ir_pass_with_alive2(lowered_ll: str | pathlib.Path, optimized_ll: str | pathlib.Path, timeout_ms: int = 3000) -> dict:
    """Section B.1: Run Alive2 (toolchain/alive-tv) directly on lowered.ll vs optimized.ll when available."""
    import os
    import shutil
    import subprocess

    alive_bin = os.environ.get("ALIVE") or shutil.which("alive-tv") or str(pathlib.Path("toolchain/alive-tv").resolve())
    if not pathlib.Path(alive_bin).is_file():
        # AUD-P3-02: a missing verifier is ABSTAIN (never a skip that could read as success)
        return {"verdict": "ABSTAIN", "reason": "ALIVE2_BINARY_NOT_FOUND"}

    proc = subprocess.run(
        [alive_bin, f"--smt-to={timeout_ms}", "--disable-undef-input", str(lowered_ll), str(optimized_ll)],
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    # AUD-P3-02: Alive2 exits 0 even when it reports a Value mismatch, and "10 incorrect transformations"
    # contains the substring "0 incorrect transformations": the exact summary lines decide (verifier.alive_gate),
    # the exit code is recorded and only ever makes a result stricter.
    from verifier.alive_gate import parse_summary
    s = parse_summary(out, proc.returncode)
    fields = s["summary"]
    if s["verdict"] == "FAIL":
        return {"verdict": "FAIL", "tool": "alive-tv", "reason": s["reason"], "exit_code": proc.returncode,
                "summary": fields, "exit_zero_with_mismatch": proc.returncode == 0, "details": out[-400:]}
    if all(v is not None for v in fields.values()) and fields["errors"] == 0 and fields["incorrect"] == 0 \
            and fields["failed-to-prove"] == 0 and fields["correct"] >= 1 and proc.returncode == 0:
        return {"verdict": "PASS", "tool": "alive-tv", "incorrect_transformations": 0, "summary": fields,
                "exit_code": proc.returncode}
    if fields.get("failed-to-prove") and "Timeout" in out:
        return {"verdict": "BOUNDED_TIMEOUT_FALLBACK", "tool": "alive-tv", "summary": fields,
                "note": "SMT timeout: not proven", "exit_code": proc.returncode}
    return {"verdict": "ABSTAIN", "tool": "alive-tv", "reason": s["reason"], "summary": fields,
            "exit_code": proc.returncode, "details": out[-400:]}
