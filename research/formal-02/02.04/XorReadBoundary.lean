import StateChunk07

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

-- Match the reads in Operands.run; the writer is a variable, so reduction
-- cannot unfold the full writeLanes/writeVec/Regs update.
def readXorWith (k : Bits 128 → Sem Unit) : Sem Unit := do
  let right ← readVec 128 0
  let _old ← readVec 128 0
  let left ← readVec 128 0
  k (zipLanes 64 (fun a b => a ^^^ b) left (Bits.zext 128 right))

theorem xor_read_boundary (k : Bits 128 → Sem Unit) (cpu : CpuModel) (r : Regs) :
    Sem.run (readXorWith k) cpu r = Sem.run (k (rawXor r)) cpu r := by
  rfl

#print axioms xor_read_boundary
end Formal0204
