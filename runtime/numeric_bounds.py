"""C-03: rigorous error bounds for softmax and rmsnorm (float32 kernel vs float64 reference rounded to float32).

All arithmetic on bounds is exact (Fraction) except square roots, which use Decimal(prec=60) with an explicit
1e-55 relative margin in the safe direction. Every bound returns its assumptions. Notation: u = 2^-24,
gamma_n = n u / (1 - n u), u64 = 2^-53."""
from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction as Fr

U = Fr(1, 2 ** 24)
U64 = Fr(1, 2 ** 53)
A_EXPL = Fr(1, 2 ** 40)          # assumption: expl / numpy float64 exp relative error <= 2^-40 (very conservative)
TINY = Fr(1, 2 ** 149)           # smallest binary32 subnormal (underflow terms)
getcontext().prec = 60
MARGIN = Fr(1, 10 ** 55)


def gamma(n: int, u: Fr = U) -> Fr:
    if n <= 0:
        return Fr(0)
    if n * u >= 1:
        raise ValueError("GAMMA_UNDEFINED")
    return n * u / (1 - n * u)


def sqrt_up(x: Fr) -> Fr:
    s = Fr((Decimal(x.numerator) / Decimal(x.denominator)).sqrt())
    return s * (1 + MARGIN)


def sqrt_down(x: Fr) -> Fr:
    s = Fr((Decimal(x.numerator) / Decimal(x.denominator)).sqrt())
    return s * (1 - MARGIN)


def exp_up(x: Fr) -> Fr:
    """e^x upper bound for small |x| (Taylor with a geometric tail bound), x <= 1e-3."""
    assert abs(x) <= Fr(1, 1000)
    term, s = Fr(1), Fr(1)
    for k in range(1, 8):
        term = term * x / k
        s += term
    return s + abs(x) ** 8                                      # tail <= |x|^8 for |x| <= 1e-3


ENC_REF = Fr(1, 2 ** 48)        # C-16: relative half-width of the rigorous exp enclosure used by the softmax reference


def softmax_bound(n: int, rho_expf: Fr, rigorous: bool = False) -> dict:
    """|K_i - R_i| <= bound for every i, inputs in [-2, 2]^n (t = x_i - max in [-4, 0]).
    rigorous=True (C-16): rho measured against the interval enclosure (no A-expl) and the reference computes exp
    through the enclosure midpoint (relative error <= ENC_REF, checked per call)."""
    if n == 0:
        return {"bound": Fr(0), "theorem": "empty"}
    a_ref = ENC_REF if rigorous else A_EXPL
    rho = rho_expf if rigorous else rho_expf + A_EXPL * (1 + rho_expf)
    th_up = (1 + rho) * exp_up(4 * U) - 1
    th_lo = 1 - (1 - rho) * (1 / exp_up(4 * U))
    th = max(th_up, th_lo)
    g = gamma(n - 1)
    upper = (1 + th) * (1 + U) / ((1 - th) * (1 - g)) - 1
    lower = 1 - (1 - th) * (1 - U) / ((1 + th) * (1 + g))
    rel_k = max(upper, lower)
    rel_r64 = (1 + a_ref + U64) * (1 + U64) / ((1 - a_ref - U64) * (1 - gamma(n, U64))) - 1
    bound = rel_k + rel_r64 + U * (1 + rel_r64)                 # E_i <= 1
    return {"bound": bound, "rel_kernel": rel_k, "rel_reference64": rel_r64, "theta": th, "gamma_n_minus_1": g,
            "theorem": "t_i = fl(x_i - m) rel u, |t| <= 4; expf rel rho (exhaustive) ; sum of positives gamma_{n-1}; one division; E_i <= 1",
            "assumptions": ["IEEE-754 binary32/64, round to nearest, no fast-math", "x in [-2, 2]^n"] + (
                ["expf of this machine: rel error vs the rigorous enclosure, exhaustive on [-4, 0] (expf_rel_rig)",
                 "reference exp: enclosure midpoint, relative half-width <= 2^-48 checked per call"] if rigorous else
                ["expf of this machine: rel error vs expl measured exhaustively on [-4, 0] (characterization expf_rel)",
                 "A-expl: expl and numpy float64 exp relative error <= 2^-40 (UNVERIFIED premise)"]),
            "unverified_premises": [] if rigorous else ["A-expl"]}


def rmsnorm_bound(n: int, bw: Fr = Fr(2), eps: Fr = Fr(1, 10 ** 6)) -> dict:
    """Bound of the float32-ACCUMULATING kernel (before C-11). Kept: it documents why that kernel missed 1e-5."""
    if n == 0:
        return {"bound": Fr(0), "theorem": "empty"}
    g = gamma(n)
    under = n * TINY / eps                                     # relative effect of underflow in the sum of squares
    beta = (1 + g) * (1 + U) ** 2 - 1 + under
    up = (1 + U) ** 3 / (sqrt_down(1 - beta) * (1 - U)) - 1
    lo = 1 - (1 - U) ** 3 / (sqrt_up(1 + beta) * (1 + U))
    rel_k = max(up, lo)
    g64 = gamma(n + 3, U64)
    beta64 = (1 + g64) * (1 + U64) ** 2 - 1
    rel_r64 = (1 + U64) ** 3 / (sqrt_down(1 - beta64) * (1 - U64)) - 1
    emax = bw * sqrt_up(Fr(n))
    bound = (rel_k + rel_r64 + U * (1 + rel_r64)) * emax + 2 * TINY
    return {"bound": bound, "rel_kernel": rel_k, "rel_reference64": rel_r64, "beta": beta, "E_max": emax,
            "theorem": "sum of squares gamma_n (any order, FMA allowed), /n, eps literal rounded, +, sqrt correctly rounded, 1/r, two products; |E_i| <= Bw sqrt(n)",
            "assumptions": ["IEEE-754, round to nearest, no fast-math", "sqrtf/sqrt correctly rounded (IEEE-754 requirement)",
                            "x in [-2, 2]^n, w in [0.2, 2]", "eps = 1e-6 (float32 literal rounded, reference double 1e-6)"]}


def z3_check_rmsnorm_factor(n: int) -> dict:
    """Independent check: for all d3..d6 in [-u, u] and q in [1 - beta, 1 + beta] with s^2 = q, s > 0:
    |(1+d4)(1+d5)(1+d6) - (1 + rel) s (1+d3)| <= ... i.e. K/E in [1 - rel, 1 + rel]. Negation must be UNSAT."""
    import z3
    from verifier.solver_policy import deterministic_check, new_solver
    b = rmsnorm_bound(n)
    beta, rel = b["beta"], b["rel_kernel"]
    s = new_solver()
    d3, d4, d5, d6, q, r = z3.Reals("d3 d4 d5 d6 q s")
    uq = z3.Q(U.numerator, U.denominator)
    for d in (d3, d4, d5, d6):
        s.add(d >= -uq, d <= uq)
    s.add(q >= z3.Q((1 - beta).numerator, (1 - beta).denominator), q <= z3.Q((1 + beta).numerator, (1 + beta).denominator))
    s.add(r > 0, r * r == q)
    num = (1 + d4) * (1 + d5) * (1 + d6)
    den = r * (1 + d3)
    relq = z3.Q(rel.numerator, rel.denominator)
    s.add(z3.Or(num > (1 + relq) * den, num < (1 - relq) * den))
    return deterministic_check(s, f"rmsnorm_factor_n{n}")


def z3_check_softmax_factor(n: int, rho_expf: Fr) -> dict:
    import z3
    from verifier.solver_policy import deterministic_check, new_solver
    b = softmax_bound(n, rho_expf)
    th, g, rel = b["theta"], b["gamma_n_minus_1"], b["rel_kernel"]
    s = new_solver()
    ti, d, sg = z3.Reals("ti d sg")
    Q = lambda f: z3.Q(f.numerator, f.denominator)
    s.add(ti >= -Q(th), ti <= Q(th), d >= -Q(U), d <= Q(U))
    s.add(sg >= (1 - Q(th)) * (1 - Q(g)), sg <= (1 + Q(th)) * (1 + Q(g)))     # S_hat / S
    num = (1 + ti) * (1 + d)
    s.add(z3.Or(num > (1 + Q(rel)) * sg, num < (1 - Q(rel)) * sg))
    return deterministic_check(s, f"softmax_factor_n{n}")


def rmsnorm_f64acc_bound(n: int, bw: Fr = Fr(2)) -> dict:
    """C-11: float32 RMSNorm kernel with binary64 accumulation (universal_kernel.emit_portable_c_kernel).
    Kernel  K_i = fl32(fl64(fl64(x_i c) w_i)), c = fl(1/fl(sqrt(fl(fl(S_k/n) + eps)))), S_k = fl64-sum of exact x_j^2.
    Exact   E_i = x_i w_i (S/n + eps)^(-1/2), eps = 1e-6 rounded to binary64 in kernel AND reference (same literal).
    The exact eps value does not enter the relative analysis (eps > 0 is added exactly-then-rounded).
    |E_i| <= Bw sqrt(n) because x_i^2 <= S. Both kernel and reference: |X - E| <= ((1+u)(1+rho64) - 1)|E|."""
    if n == 0:
        return {"bound": Fr(0), "theorem": "empty"}
    g64 = gamma(max(n - 1, 0), U64) if n > 1 else Fr(0)
    # a = (S(1+g)/n)(1+d1) + eps, then (1+d2): relative to A = S/n + eps
    beta_k = (1 + g64) * (1 + U64) ** 2 - 1
    # c = A^(-1/2) * (1+beta)^(-1/2) * (1+d3)^(-1) * (1+d4)
    up_k = (1 + U64) ** 3 / (sqrt_down(1 - beta_k) * (1 - U64)) - 1
    lo_k = 1 - (1 - U64) ** 3 / (sqrt_up(1 + beta_k) * (1 + U64))
    rho_k = max(up_k, lo_k)                          # includes the two products x*c, *w (2 of the 3 factors)
    # reference: numpy mean (pairwise/any order: gamma_n in binary64) then the same chain
    g64r = gamma(n, U64)
    beta_r = (1 + g64r) * (1 + U64) ** 2 - 1
    up_r = (1 + U64) ** 3 / (sqrt_down(1 - beta_r) * (1 - U64)) - 1
    lo_r = 1 - (1 - U64) ** 3 / (sqrt_up(1 + beta_r) * (1 + U64))
    rho_r = max(up_r, lo_r)
    emax = bw * sqrt_up(Fr(n))
    rel_k = (1 + U) * (1 + rho_k) - 1                # final rounding to float32
    rel_r = (1 + U) * (1 + rho_r) - 1
    bound = (rel_k + rel_r) * emax + 2 * TINY          # float32 subnormal rounding of tiny outputs (absolute)
    return {"bound": bound, "rel_kernel": rel_k, "rel_reference": rel_r, "rho64_kernel": rho_k, "beta64_kernel": beta_k,
            "E_max": emax,
            "theorem": "x^2 exact in binary64; binary64 sum gamma_{n-1}; /n, +eps, sqrt, 1/r, x*c, *w each one binary64 rounding; one float32 rounding; reference: numpy float64 (gamma_n) same chain; |E_i| <= Bw sqrt(n)",
            "assumptions": ["IEEE-754 binary32/binary64, round to nearest, no fast-math", "sqrt correctly rounded (IEEE-754)",
                            "x in [-2, 2]^n (any finite float32 works: squares exact, no overflow for |x| < 2^64)",
                            "|w| <= Bw", "eps = 1e-6 as the same binary64 literal in kernel and reference"]}


def z3_check_rmsnorm_f64acc_factor(n: int) -> dict:
    """Independent QF_NRA check of the kernel factor: for all d1..d4 in [-u64, u64] (binary64 roundings) and
    q in [1 - beta, 1 + beta], s > 0, s^2 = q: (1+d2)(1+d3)(1+d4)/(s (1+d1)) lies in [1 - rho, 1 + rho]."""
    import z3
    from verifier.solver_policy import deterministic_check, new_solver
    b = rmsnorm_f64acc_bound(n)
    beta, rho = b["beta64_kernel"], b["rho64_kernel"]
    Q = lambda f: z3.Q(f.numerator, f.denominator)
    s = new_solver()
    d1, d2, d3, d4, q, r = z3.Reals("d1 d2 d3 d4 q s")
    for d in (d1, d2, d3, d4):
        s.add(d >= -Q(U64), d <= Q(U64))
    s.add(q >= Q(1 - beta), q <= Q(1 + beta), r > 0, r * r == q)
    num = (1 + d2) * (1 + d3) * (1 + d4)
    den = r * (1 + d1)
    s.add(z3.Or(num > (1 + Q(rho)) * den, num < (1 - Q(rho)) * den))
    return deterministic_check(s, f"rmsnorm_f64acc_factor_n{n}")


# ---- C-12: composite block RMSNorm -> RoPE -> Softmax -> gate -> SwiGLU ----

INV_E_UP = Fr(36788, 100000)          # > 1/e = 0.3678794...; silu'(x) <= 1 + 1/e (proof in C-12 gate result)
SQRT2_UP = Fr(141422, 100000)         # > sqrt(2) = 1.4142135...


def _softmax_rel(n: int, rho: Fr, tmax: Fr) -> tuple[Fr, Fr]:
    """(kernel rel vs exact, reference rel vs exact incl. float32 rounding), inputs with t = x - max in [-tmax, 0]."""
    rho_t = rho                                                     # C-16: measured against the rigorous enclosure
    th_up = (1 + rho_t) * exp_up(tmax * U) - 1
    th_lo = 1 - (1 - rho_t) * (1 / exp_up(tmax * U))
    th = max(th_up, th_lo)
    g = gamma(max(n - 1, 0)) if n > 1 else Fr(0)
    rel_k = max((1 + th) * (1 + U) / ((1 - th) * (1 - g)) - 1, 1 - (1 - th) * (1 - U) / ((1 + th) * (1 + g)))
    rel_r64 = (1 + ENC_REF + U64) * (1 + U64) / ((1 - ENC_REF - U64) * (1 - gamma(n, U64))) - 1
    return rel_k, rel_r64 + U * (1 + rel_r64)


def _silu_rel(rho: Fr, u: Fr) -> Fr:
    """x/(1+e(-x)) * b with e rel rho, three roundings u: out/(silu(x) b) in [(1-u)^2/((1+rho)(1+u)), (1+u)^2/((1-rho)(1-u))]."""
    return max((1 + u) ** 2 / ((1 - rho) * (1 - u)) - 1, 1 - (1 - u) ** 2 / ((1 + rho) * (1 + u)))


def composite_block_bound(n: int, rho_expf: Fr, rho_np32: Fr, wb: Fr = Fr(3, 2), upb: Fr = Fr(3, 2),
                          cs_sum: Fr | None = None, exp_domain: Fr = Fr(64)) -> dict:
    """|K_out - R_out| for every output element, by E_{i+1} <= eps_k + delta_r + L E_i (kernel/reference vs exact).
    Returns None-like dict with status UNVERIFIED when a stage leaves the characterized exp domain."""
    if n <= 0 or n % 2:
        return {"status": "UNVERIFIED", "reason": "n must be positive and even"}
    cs = cs_sum if cs_sum is not None else SQRT2_UP * (1 + U)
    st = {}
    r1 = rmsnorm_f64acc_bound(n, bw=wb)
    E1 = r1["bound"]
    H1 = r1["E_max"] + E1
    st["rmsnorm"] = {"E": E1, "H": H1}
    g2, g2_64 = gamma(2), gamma(2, U64)
    lin = cs * H1
    ek2, dr2 = g2 * lin, (U * (1 + g2_64) + g2_64) * lin
    E2 = ek2 + dr2 + cs * E1
    H2 = cs * H1 + max(ek2, dr2)
    st["rope"] = {"eps_k": ek2, "delta_r": dr2, "L": cs, "E": E2, "H": H2}
    tmax = 2 * H2
    if tmax > exp_domain:
        return {"status": "UNVERIFIED", "reason": f"softmax argument range {float(tmax):.3g} beyond characterized exp domain", "stages": st}
    ek3, dr3 = _softmax_rel(n, rho_expf, tmax)
    E3 = ek3 + dr3 + E2 / 2
    P = 1 + max(ek3, dr3)
    st["softmax"] = {"eps_k": ek3, "delta_r": dr3, "L": Fr(1, 2), "E": E3, "P": P, "tmax": tmax}
    E4 = P * E2 + H2 * E3 + (2 * U + U64 * (1 + U)) * P * H2
    H4 = P * H2 * (1 + U) * (1 + U64)
    st["gate"] = {"E": E4, "H": H4}
    if H4 > exp_domain:
        return {"status": "UNVERIFIED", "reason": "swiglu argument beyond characterized exp domain", "stages": st}
    ek5 = _silu_rel(rho_expf, U) * H4 * upb
    dr5 = _silu_rel(rho_np32, U) * H4 * upb
    L5 = (1 + INV_E_UP) * upb
    E5 = ek5 + dr5 + L5 * E4
    st["swiglu"] = {"eps_k": ek5, "delta_r": dr5, "L": L5, "E": E5}
    return {"status": "PROVEN", "bound": E5, "stages": st,
            "theorem": "E_{i+1} <= eps_k(k vs exact) + delta_r(r vs exact) + L_f E_i per stage; gate by the product rule",
            "domain": {"x": [-2, 2], "|w|<=": float(wb), "|c|+|s|<=": float(cs), "|c|,|s|<=": 1, "|up|<=": float(upb)},
            "assumptions": ["IEEE-754 binary32/64 round to nearest, no fast-math",
                            "glibc expf and numpy float32 exp of this machine: rigorous enclosure, exhaustive on [-64,64] (C-16)",
                            "softmax reference exp: enclosure midpoint, half-width <= 2^-48 checked per call",
                            "sqrt correctly rounded (IEEE-754)"], "unverified_premises": []}


# ---- C22-NR: binary64 kernels on a cross target (rmsnorm, softmax) ----

ETA64 = Fr(1, 2 ** 1074)              # smallest binary64 subnormal: absolute error of one underflowing rounding <= ETA64/2
EPS_D = Fr(1e-06)                     # the kernel's literal 1e-06 as a binary64 value (the reference uses the same value)
A_EXP64 = Fr(1, 2 ** 52)              # ASSUMPTION A-EXP64: target exp(double) relative error <= 2^-52 on [-4, 0]
REF_ALLOW = Fr(1, 2 ** 140)           # allowance for the interval-enclosure reference (half-width checked per element)


def rmsnorm_f64_bound(n: int, bw: Fr = Fr(2)) -> dict:
    """binary64 RMSNorm kernel  K_i = fl(fl(x_i c) w_i), c = fl(1/fl(sqrt(fl(fl(S^/n) + eps)))), S^ = binary64
    sum of x_j^2 (any order; each square rounded or fused into the sum).  Exact E_i = x_i w_i (S/n + eps)^(-1/2).
    Underflow is explicit:  S^ = S(1+t) + z, |t| <= gamma_n, |z| <= n ETA64;  fl(S^/n) adds <= ETA64/2;  the
    two output products add <= ETA64/2 each (|w| <= Bw).  Everything after the sum is normal (A >= eps).
    |K_i - E_i| <= rho |E_i| + (Bw+1) ETA64,  |E_i| <= Bw sqrt(n)  (x_i^2 <= S)."""
    if n == 0:
        return {"bound": Fr(0), "theorem": "empty"}
    u = U64
    beta1 = (1 + gamma(n, u)) * (1 + u) - 1 + 2 * ETA64 / EPS_D       # (S^/n rounded) + eps, relative to S/n + eps
    beta_k = (1 + beta1) * (1 + u) - 1                                 # the rounding of the addition
    up = (1 + u) ** 3 / (sqrt_down(1 - beta_k) * (1 - u)) - 1          # (1+d4)(1+d5)(1+d6) / ((1+d3) sqrt(q))
    lo = 1 - (1 - u) ** 3 / (sqrt_up(1 + beta_k) * (1 + u))
    rho = max(up, lo)
    emax = bw * sqrt_up(Fr(n))
    bound = rho * emax + (bw + 1) * ETA64 + REF_ALLOW * emax
    return {"bound": bound, "rho": rho, "beta_k": beta_k, "E_max": emax,
            "theorem": "binary64: sum of squares gamma_n (+ n ETA64 underflow), /n, +eps, sqrt, 1/r, x*c, *w each one rounding; |E_i| <= Bw sqrt(n); reference = rigorous enclosure (half-width <= 2^-140 E_max, checked)",
            "assumptions": ["IEEE-754 binary64, round to nearest, no fast-math (FMA contraction allowed)",
                            "sqrt is correctly rounded: CHECKED per executable (the kernel's sqrt reaches the hardware instruction)",
                            "x finite, |w| <= Bw = 2", "eps = binary64(1e-06) in kernel and reference"],
            "unverified_premises": []}


def softmax_f64_bound(n: int, rho_exp: Fr = A_EXP64) -> dict:
    """binary64 softmax kernel: m = max (exact), t_i = fl(x_i - m) (|t - tau| <= u|tau| <= 4u, tau in [-4, 0]),
    e_i = exp(t_i)(1 + r_i) with |r_i| <= rho_exp (ASSUMPTION A-EXP64 for the target libm), S^ = binary64 sum of
    positive terms gamma_{n-1}, out_i = fl(e_i / S^).  No underflow: e_i >= e^-4 (1-rho), out_i >= e^-4/(2n).
    |K_i - E_i| <= rel E_i <= rel  (E_i <= 1)."""
    if n == 0:
        return {"bound": Fr(0), "theorem": "empty"}
    u = U64
    th = max((1 + rho_exp) * exp_up(4 * u) - 1, 1 - (1 - rho_exp) / exp_up(4 * u))
    g = gamma(max(n - 1, 0), u) if n > 1 else Fr(0)
    rel = max((1 + th) * (1 + u) / ((1 - th) * (1 - g)) - 1, 1 - (1 - th) * (1 - u) / ((1 + th) * (1 + g)))
    return {"bound": rel + REF_ALLOW, "rel_kernel": rel, "theta": th, "gamma_n_minus_1": g,
            "theorem": "binary64: t = fl(x - max) rel u (|t| <= 4); target exp rel rho (A-EXP64); positive sum gamma_{n-1}; one division; E_i <= 1; reference = rigorous enclosure",
            "assumptions": ["IEEE-754 binary64, round to nearest, no fast-math", "x in [-2, 2]^n (checked per call: max - min <= 4)",
                            "A-EXP64: target exp(double) relative error <= 2^-52 on [-4, 0] (UNVERIFIED premise; falsification sample per target: exp_rel_f64)"],
            "unverified_premises": ["A-EXP64"]}


def z3_check_rmsnorm_f64_factor(n: int) -> dict:
    """Independent QF_NRA check: d3..d6 in [-u64, u64], q in [1 - beta_k, 1 + beta_k], s > 0, s^2 = q:
    (1+d4)(1+d5)(1+d6) / (s (1+d3)) in [1 - rho, 1 + rho]. The negation must be UNSAT."""
    import z3
    from verifier.solver_policy import deterministic_check, new_solver
    b = rmsnorm_f64_bound(n)
    Q = lambda f: z3.Q(f.numerator, f.denominator)
    s = new_solver()
    d3, d4, d5, d6, q, r = z3.Reals("d3 d4 d5 d6 q s")
    for d in (d3, d4, d5, d6):
        s.add(d >= -Q(U64), d <= Q(U64))
    s.add(q >= Q(1 - b["beta_k"]), q <= Q(1 + b["beta_k"]), r > 0, r * r == q)
    num, den = (1 + d4) * (1 + d5) * (1 + d6), r * (1 + d3)
    s.add(z3.Or(num > (1 + Q(b["rho"])) * den, num < (1 - Q(b["rho"])) * den))
    return deterministic_check(s, f"rmsnorm_f64_factor_n{n}")


def z3_check_softmax_f64_factor(n: int) -> dict:
    import z3
    from verifier.solver_policy import deterministic_check, new_solver
    b = softmax_f64_bound(n)
    th, g, rel = b["theta"], b["gamma_n_minus_1"], b["rel_kernel"]
    Q = lambda f: z3.Q(f.numerator, f.denominator)
    s = new_solver()
    ti, d, sg = z3.Reals("ti d sg")
    s.add(ti >= -Q(th), ti <= Q(th), d >= -Q(U64), d <= Q(U64))
    s.add(sg >= (1 - Q(th)) * (1 - Q(g)), sg <= (1 + Q(th)) * (1 + Q(g)))
    num = (1 + ti) * (1 + d)
    s.add(z3.Or(num > (1 + Q(rel)) * sg, num < (1 - Q(rel)) * sg))
    return deterministic_check(s, f"softmax_f64_factor_n{n}")
