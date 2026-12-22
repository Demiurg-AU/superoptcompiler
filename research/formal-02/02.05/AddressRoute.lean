import StateExact

namespace Formal020501
open X86 X86.Insn
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

def sourceAddr (off : Bits 64) : Address :=
  ⟨.ds, .regs (some .rdi) none, off, .b64⟩

def offsetWord (r : Regs) (off : Bits 64) : Bits 64 :=
  Bits.zext 64 (Bits.zext 64 ((r.gpr.get .rdi + 0#64) + off))

-- This is the real model's effective address computation, before
-- segmentation, translation, alignment, or reading memory.
theorem effective_address_route (off : Bits 64) :
    effectiveAddress (sourceAddr off) =
      (do let r ← Sem.regs; pure (offsetWord r off)) := by
  rfl

theorem offset_word_normalized (r : Regs) (off : Bits 64) :
    offsetWord r off = r.gpr.get .rdi + off := by
  simp only [offsetWord, Bits.zext, BitVec.setWidth_eq, BitVec.add_zero]

#print axioms effective_address_route
#print axioms offset_word_normalized
end Formal020501
