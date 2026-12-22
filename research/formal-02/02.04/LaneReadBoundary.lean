import StateChunk08

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

-- Keep the destination writer abstract during reduction of register reads.
def mergeZeroWith (k : Bits 128 → Sem Unit) : Sem Unit := do
  let rest ← readVec 128 0
  let lanes ← (pure (List.range (128 / 64)) : Sem (List Nat))
  let merged := setLanes rest (lanes.map fun i => (i, (0#128).lane 64 i))
  k (Bits.zext (max 128 128) merged)

theorem lane_read_boundary (k : Bits 128 → Sem Unit) (cpu : CpuModel) (r : Regs) :
    Sem.run (mergeZeroWith k) cpu r = Sem.run (k (0#128)) cpu r := by
  have hr : Sem.run (mergeZeroWith k) cpu r =
      Sem.run (k (Bits.zext 128 (setLanes (preLow128 r) [(0,0#64),(1,0#64)]))) cpu r := by
    rfl
  have hz : Bits.zext 128 (setLanes (preLow128 r) [(0,0#64),(1,0#64)]) = 0#128 := by
    simp only [clear_two_lanes, Bits.zext, BitVec.setWidth_eq]
  exact hr.trans (congrArg (fun x : Bits 128 => Sem.run (k x) cpu r) hz)

#print axioms lane_read_boundary
end Formal0204
