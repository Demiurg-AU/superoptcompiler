# FORMAL-02.04-R6

R5 verified twelve original theorems and all seven helper obligations. The
first failure is theorem 13 (xor_low256): the conditional width of the
zero-extension is not reduced by the previous simp proof.

Use the actual Boolean equality with congrArg over a fixed-result-width
function, and separately discharge the closed zero-extension and slice
equalities using kernel decision. Apply the same proof-body repair to
theorems 14 and 15, which use the same conditional width. All 22 original
statements remain unchanged. No new named helper obligation or axiom is
introduced. No upstream model changes.

Reuse 12 original and all 7 helper OLEAN artifacts with sealed R5
provenance and an import axiom audit; resume at theorem 13. Only count
successful Lean modules with allowed axioms. Production HOLD.
