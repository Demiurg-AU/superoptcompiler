import OperandRoute

namespace Formal020501
open X86 X86.Insn
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

-- Lane operator and control routing, not a proof of all binary64 results.
theorem double_control_binding (c : Mxcsr) :
    Precision.control c .double = c ∧
    Precision.rounding .mxcsr .double = .mxcsr ∧
    Rounding.apply c .mxcsr = c := by
  exact ⟨rfl,rfl,rfl⟩

theorem double_add_lane_route (c : Mxcsr) (old x y : Bits 64) :
    FloatOp.add.apply .double c old x y =
      Ieee.binary Precision.double.format c (Ieee.add c.mode) x y := by
  rfl

-- Exact intermediate sum of a positive finite significand with +0,
-- before unpack/pack, rounding, NaNs, exceptions, and the vector write.
theorem positive_finite_exact_sum (m : RoundMode) (u : Nat) :
    Ieee.add m (.finite false 0) (.finite false u) = .ratio false u 1 := by
  simp [Ieee.add]

#print axioms double_control_binding
#print axioms double_add_lane_route
#print axioms positive_finite_exact_sum
end Formal020501
