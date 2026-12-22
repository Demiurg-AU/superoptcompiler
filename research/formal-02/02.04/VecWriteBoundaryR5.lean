import StateChunk09

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

-- Separate the VEX upper-zero computation from the state update.
def writeZeroWith (k : Bits 512 → Sem Unit) : Sem Unit := do
  let upper ← (pure (0#512) : Sem (Bits 512))
  k (upper.splice 0 (0#128))

theorem vec_write_expanded :
    writeVec .vex 0 (0#128) = writeZeroWith (setVec 0) := by
  rfl

theorem vec_zero_boundary (k : Bits 512 → Sem Unit) (cpu : CpuModel) (r : Regs) :
    Sem.run (writeZeroWith k) cpu r = Sem.run (k (0#512)) cpu r := by
  have hr : Sem.run (writeZeroWith k) cpu r =
      Sem.run (k (Bits.splice (0#512) 0 (0#128))) cpu r := by
    rfl
  have hz : Bits.splice (0#512) 0 (0#128) = 0#512 := by
    decide +kernel
  exact hr.trans (congrArg (fun x : Bits 512 => Sem.run (k x) cpu r) hz)

theorem vec_set_zero_run (cpu : CpuModel) (r : Regs) :
    Sem.run (setVec 0 (0#512)) cpu r = .ret (xorPost r) := by
  have h : setVec 0 (0#512) = Sem.modifyRegs xorPost := by
    funext c s
    simp only [setVec, Sem.modifyRegs, xorPost]
  have hr (f : Regs → Regs) : Sem.run (Sem.modifyRegs f) cpu r = .ret (f r) := by
    rfl
  exact (congrArg (fun m : Sem Unit => Sem.run m cpu r) h).trans (hr xorPost)

#print axioms vec_write_expanded
#print axioms vec_zero_boundary
#print axioms vec_set_zero_run
end Formal0204
