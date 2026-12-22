import GuardRunBoundary

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

-- Decode witness fixes the exact instruction. Its execution unit is
-- computed independently of any machine state or instruction body.
theorem xor_unit_enter : xorExpected.unit.enter = requireSimd .vex := by
  rfl

theorem xor_dispatch_expanded :
    xorExpected.dispatch = sequenceWith (requireSimd .vex) xorExpected.exec := by
  simp only [Instr.dispatch, sequenceWith, xor_unit_enter]

#print axioms xor_unit_enter
#print axioms xor_dispatch_expanded
end Formal0204
