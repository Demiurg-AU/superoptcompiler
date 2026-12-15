# C-17 addendum — cvc5 sweep over the repository's queries (finished after commit b17f32a)

Result (sweep-cvc5.json, 1897 s): 37 targets, 48 queries; z3 fresh-process recheck UNSAT 48/48 (same solver).
cvc5 on the identical text:

| cvc5 status | count | meaning |
|---|---|---|
| UNSAT_CROSS_SOLVER | 36 | independent agreement, cvc5 internal proof check on; external proof check NOT_TESTED |
| CVC5_ERROR | 6 | query text uses z3-only operators: `**` (fp8 dequant) and `fp.to_ieee_bv` (gemm, hadamard/mxfp4, conv2d x2, pool2d). Not standard SMT-LIB; cvc5 refuses to parse. NOT_TESTED by a second solver |
| CVC5_TIMEOUT | 6 | 300 s: online_flash_gqa, speculative_tree_mask, int8_vnni, rmsnorm_factor n=2/18/130. NOT_TESTED |
| disagreement (DISPUTED) | 0 | — |

Deviation from preregistration: the prereg said "all 51 repository queries of C-10". 48 ran. The 3 missing are
`z3_check_softmax_factor(n, rho[host])` for n = 2, 18, 130: they need the host softmax characterization, which no
longer applies after ENV-INCIDENT-01. They remain NOT_TESTED by cvc5.

Status per query: 36 UNSAT -> VERIFIED_DERIVED (two solvers). 15 stay PLAUSIBLE_UNVERIFIED (single solver).
Open: a dialect translation for `**` / `fp.to_ieee_bv`, or a cvc5 run with a longer budget; neither is done here.
