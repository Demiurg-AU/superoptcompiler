import X86

namespace Formal0203
open X86 X86.Insn
set_option maxRecDepth 32768
set_option maxHeartbeats 0

def dialect := Encode.baseline .long64 [.sse, .sse2, .avx]
def noAvx := Encode.baseline .long64 [.sse, .sse2]
def xorExpected : Instr :=
  .simdInt (.floatLogic .xor .double (.vex .v128 0 0 (.reg 0)))
def addExpected (off : BitVec 64) : Instr :=
  .simdFloat (.packed .add .double
    (.vex .v256 0 0 (.mem ⟨.ds, .regs (some .rdi) none, off, .b64⟩)))
def retExpected : Instr := .branch (.ret .b64 0)

-- The byte constants below are generated from the four bound ELF symbols.
-- EXACT_BYTES_INSERT

theorem xor_exact : decodeBytes dialect fixedXor = some xorExpected := by decide +kernel
theorem fixed_add_exact : decodeBytes dialect fixedAdd = some (addExpected 48) := by decide +kernel
theorem defective_add_exact : decodeBytes dialect defectiveAdd = some (addExpected 32) := by decide +kernel
theorem ret_exact : decodeBytes dialect fixedRet = some retExpected := by decide +kernel
theorem offset_distinct : addExpected 48 ≠ addExpected 32 := by decide +kernel
theorem truncate_rejected : decodeBytes dialect (fixedAdd.take 4) = none := by decide +kernel
theorem noavx_rejected : decodeBytes noAvx fixedXor = none := by decide +kernel
theorem fixed_partition : fixedXor ++ fixedAdd ++ fixedRet = fixedBody := by decide +kernel
theorem defective_partition : fixedXor ++ defectiveAdd ++ fixedRet = defectiveBody := by decide +kernel

#print axioms xor_exact
#print axioms fixed_add_exact
#print axioms defective_add_exact
#print axioms ret_exact
#print axioms offset_distinct
#print axioms truncate_rejected
#print axioms noavx_rejected
#print axioms fixed_partition
#print axioms defective_partition
end Formal0203
