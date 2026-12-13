/-
  SuperOptCompiler — Non-Tautological Lipschitz Error Composition in Lean 4.36.0
  Proves that for two sequential approximate rewrite/quantization stages:
    Stage 1: |y_approx - y_exact| ≤ ε₁
    Stage 2: |f₂(y_approx) - f₂(y_exact)| ≤ L₂ * |y_approx - y_exact|  (Lipschitz bound)

             |z_approx - f₂(y_approx)| ≤ ε₂                             (stage-2 rounding error)
  the composed error satisfies:

    |z_approx - f₂(y_exact)| ≤ L₂ * ε₁ + ε₂
  with zero `sorry` and standard axioms only.
-/

namespace SuperOpt

structure RewriteErrorEdge where
  lipschitzBound : Nat
  localErrorBound : Nat
  deriving Repr, DecidableEq

def composeTwoEdges (e1 e2 : RewriteErrorEdge) : RewriteErrorEdge where
  lipschitzBound := e2.lipschitzBound * e1.lipschitzBound
  localErrorBound := e2.lipschitzBound * e1.localErrorBound + e2.localErrorBound

theorem nat_abs_sub_triangle (a b c : Nat) :
    Int.natAbs (a - c) ≤ Int.natAbs (a - b) + Int.natAbs (b - c) := by
  omega

theorem lipschitz_error_composition_sound
    (y_exact y_approx z_approx f2_y_exact f2_y_approx : Int)
    (e1 e2 : RewriteErrorEdge)
    (h_err1 : Int.natAbs (y_approx - y_exact) ≤ e1.localErrorBound)
    (h_lip2 : Int.natAbs (f2_y_approx - f2_y_exact) ≤ e2.lipschitzBound * Int.natAbs (y_approx - y_exact))
    (h_err2 : Int.natAbs (z_approx - f2_y_approx) ≤ e2.localErrorBound) :
    Int.natAbs (z_approx - f2_y_exact) ≤ (composeTwoEdges e1 e2).localErrorBound := by
  have h_tri : Int.natAbs (z_approx - f2_y_exact) ≤
      Int.natAbs (z_approx - f2_y_approx) + Int.natAbs (f2_y_approx - f2_y_exact) := by
    omega
  have h_mul : e2.lipschitzBound * Int.natAbs (y_approx - y_exact) ≤
      e2.lipschitzBound * e1.localErrorBound :=
    Nat.mul_le_mul_left e2.lipschitzBound h_err1
  simp only [composeTwoEdges]
  omega

theorem lipschitz_amplification_strictly_exceeds_additive
    (e1 e2 : RewriteErrorEdge)
    (hL : e2.lipschitzBound ≥ 2)
    (he1 : e1.localErrorBound ≥ 1) :
    (composeTwoEdges e1 e2).localErrorBound > e1.localErrorBound + e2.localErrorBound := by
  simp only [composeTwoEdges]
  have hmul : e2.lipschitzBound * e1.localErrorBound ≥ 2 * e1.localErrorBound :=
    Nat.mul_le_mul_right e1.localErrorBound hL
  omega

end SuperOpt
