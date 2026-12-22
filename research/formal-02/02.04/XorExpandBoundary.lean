import XorReadBoundary

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

-- Unfold only the exact decoded instruction, its operand shape and the read
-- dispatch. Neither the vector write nor the machine state is unfolded.
theorem xor_exec_expanded :
    xorExpected.exec = readXorWith (writeLanes xorShape 0) := by
  simp only [xorExpected, Instr.exec, SimdInt.run,
    SsePrecision.precision, SsePrecision.ieee, IeeePrecision.precision,
    Precision.lane, Size.bits, Packed.operands, VexLength.length, VecMem.source,
    Operands.run, Shape.faultSuppression, Shape.bits, Length.bits, Shape.whole,
    readSource, LogicOp.packedOp, PackedOp.apply, xorShape, readXorWith]

#print axioms xor_exec_expanded
end Formal0204
