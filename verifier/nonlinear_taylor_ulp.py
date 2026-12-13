"""First-Order Taylor Round-Off Estimator (ESTIMATE) & Realistic 8-Row Shared-Memory Bank-Conflict Checker."""
import math
import z3
from verifier.independent_smt_checker import build_smt2_proof_object, verify_smt2_proof_independently

UNIT_ROUNDOFF = {"f32": 2.0 ** -24, "bf16": 2.0 ** -8, "f64": 2.0 ** -53}

def estimate_nonlinear_taylor_error_bound(
    op_kind: str = "silu",
    input_bound: float = 4.0,
    input_delta: float = 1e-4,
    dtype: str = "f32",
) -> dict:
    """First-order analytical error estimate |fl(f(x + dx)) - f(x)| <= L_f * |dx| + u * M_f.
    Returns verdict='ESTIMATE' because Lipschitz constants are analytical approximations,
    not SMT/Lean-verified interval proofs.
    """
    if dtype not in UNIT_ROUNDOFF:
        raise ValueError(f"UNSUPPORTED_DTYPE: {dtype}")
    if input_bound <= 0.0 or input_delta < 0.0:
        raise ValueError("INVALID_INTERVAL_BOUNDS")

    u = UNIT_ROUNDOFF[dtype]
    b = float(input_bound)
    if op_kind == "exp":
        max_val = math.exp(b)
        lipschitz = math.exp(b)
    elif op_kind == "silu":
        max_val = b / (1.0 + math.exp(-b))
        lipschitz = 1.1
    elif op_kind == "rsqrt":
        min_x = 1.0 / max(1.0, b)
        max_val = 1.0 / math.sqrt(min_x)
        lipschitz = 0.5 * (min_x ** -1.5)
    else:
        raise ValueError(f"UNSUPPORTED_NONLINEAR_OP: {op_kind}")

    est_err = lipschitz * float(input_delta) + u * max_val
    return {
        "verdict": "ESTIMATE",
        "op_kind": op_kind,
        "dtype": dtype,
        "input_bound": b,
        "input_delta": float(input_delta),
        "lipschitz_constant_L": lipschitz,
        "max_output_magnitude_M": max_val,
        "estimated_nonlinear_error_bound": est_err,
    }

prove_nonlinear_taylor_error_bound = estimate_nonlinear_taylor_error_bound

def verify_shared_memory_swizzle_model(swizzle_mode: str = "xor_row_bit2") -> dict:
    """Model a realistic 16x16 fp16 tile (row stride = 32 bytes = 8 banks of 4 bytes)
    during an 8-row x 16-byte (4-bank chunk) ldmatrix phase across 8 threads (t0..t7):
      - `none` or `xor_row_bit0` (`chunk ^ (r & 1)`): MUST find a bank conflict (`SAT` -> `FAIL`),
        proving the test/model is non-vacuous.
      - `xor_row_bit2` (`chunk ^ ((r >> 2) & 1)`): proves all 8 threads hit 8 distinct 4-bank
        chunks (`UNSAT` -> `PASS`) in Z3 QF_BV.
    """
    if swizzle_mode not in ("none", "xor_row_bit0", "xor_row_bit2"):
        raise ValueError(f"UNSUPPORTED_SWIZZLE_MODE: {swizzle_mode}")

    s = z3.Solver()
    s.set(timeout=3000)
    t1, t2 = z3.BitVecs("t1 t2", 8)

    def chunk_bank_base(tid: z3.BitVecRef) -> z3.BitVecRef:
        # 8 rows r in 0..7; each row is 8 banks wide; chunk in {0, 1} selects lower/upper 16 bytes (4 banks)
        r = tid & z3.BitVecVal(7, 8)
        chunk = z3.BitVecVal(0, 8)
        if swizzle_mode == "xor_row_bit0":
            swz_chunk = chunk ^ (r & z3.BitVecVal(1, 8))
        elif swizzle_mode == "xor_row_bit2":
            swz_chunk = chunk ^ (z3.LShR(r, 2) & z3.BitVecVal(1, 8))
        else:
            swz_chunk = chunk
        return ((r * z3.BitVecVal(8, 8)) + (swz_chunk * z3.BitVecVal(4, 8))) & z3.BitVecVal(31, 8)

    s.add(z3.ULT(t1, 8), z3.ULT(t2, 8), t1 != t2, chunk_bank_base(t1) == chunk_bank_base(t2))
    smt2_obj = build_smt2_proof_object(s, theorem_name=f"ldmatrix_8row_bank_check_{swizzle_mode}", logic="QF_BV")

    if s.check() == z3.unsat:
        indep = verify_smt2_proof_independently(smt2_obj)
        return {
            "verdict": "PASS",
            "swizzle_mode": swizzle_mode,
            "bank_conflicts_proven_zero": True,
            "smt2_proof_object": smt2_obj,
            "independent_verification": indep,
        }
    m = s.model()
    return {
        "verdict": "FAIL",
        "swizzle_mode": swizzle_mode,
        "bank_conflicts_proven_zero": False,
        "counterexample_threads": {"t1": str(m[t1]), "t2": str(m[t2])},
    }
