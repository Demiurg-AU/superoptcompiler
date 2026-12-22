import AddressRoute

namespace Formal020501
open X86 X86.Insn Formal0203
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

def addShape : Shape := .whole .vex .v256 .b64
def addPacked (off : Bits 64) : Packed FloatSource :=
  .vex .v256 0 0 (.mem (sourceAddr off))

theorem add_operand_binding (off : Bits 64) :
    (addPacked off).operands FloatSource.source .b64 =
      ⟨addShape, 0, 0, .mem (sourceAddr off)⟩ := by
  rfl

theorem add_shape_binding :
    addShape.lanes = [0,1,2,3] ∧ addShape.bytes = 32 := by
  decide +kernel

theorem add_rounding_binding (off : Bits 64) :
    (addPacked off).rounding = .mxcsr := by
  rfl

theorem add_load_route (off : Bits 64) :
    loadVec addShape .ordinary 256 (sourceAddr off) =
      loadUnmasked .ordinary 256 (sourceAddr off) := by
  rfl

-- Do not unfold the entire floating-point execution computation.
theorem add_exec_route (off : Bits 64) :
    (addExpected off).exec =
      (addPacked off).run .double (FloatOp.add.apply .double) := by
  simp only [addExpected, sourceAddr, addPacked, Instr.exec, SimdFloat.run]

#print axioms add_operand_binding
#print axioms add_shape_binding
#print axioms add_rounding_binding
#print axioms add_load_route
#print axioms add_exec_route
end Formal020501
