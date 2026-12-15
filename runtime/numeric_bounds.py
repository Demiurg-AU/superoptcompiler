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


def softmax_bound(n: int, rho_expf: Fr) -> dict:
    """|K_i - R_i| <= bound for every i, inputs in [-2, 2]^n (t = x_i - max in [-4, 0])."""
    if n == 0:
        return {"bound": Fr(0), "theorem": "empty"}
    rho = rho_expf + A_EXPL * (1 + rho_expf)                    # true expf error from measured-vs-expl
    th_up = (1 + rho) * exp_up(4 * U) - 1
    th_lo = 1 - (1 - rho) * (1 / exp_up(4 * U))
    th = max(th_up, th_lo)
    g = gamma(n - 1)
    upper = (1 + th) * (1 + U) / ((1 - th) * (1 - g)) - 1
    lower = 1 - (1 - th) * (1 - U) / ((1 + th) * (1 + g))
    rel_k = max(upper, lower)
    rel_r64 = (1 + A_EXPL + U64) * (1 + U64) / ((1 - A_EXPL - U64) * (1 - gamma(n, U64))) - 1
    bound = rel_k + rel_r64 + U * (1 + rel_r64)                 # E_i <= 1
    return {"bound": bound, "rel_kernel": rel_k, "rel_reference64": rel_r64, "theta": th, "gamma_n_minus_1": g,
            "theorem": "t_i = fl(x_i - m) rel u, |t| <= 4; expf rel rho (exhaustive) ; sum of positives gamma_{n-1}; one division; E_i <= 1",
            "assumptions": ["IEEE-754 binary32/64, round to nearest, no fast-math", "x in [-2, 2]^n",
                            "expf of this machine: rel error vs expl measured exhaustively on [-4, 0] (characterization expf_rel)",
                            "A-expl: expl and numpy float64 exp relative error <= 2^-40"]}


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
