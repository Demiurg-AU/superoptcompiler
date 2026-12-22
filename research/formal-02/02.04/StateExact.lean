import DecodeExact

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 0

-- Proofs about the upstream word operators, not a second definition of them.
theorem splice_zero_bit {n m : Nat} (x : Bits n) (lo i : Nat) (hi : i < n) :
    (x.splice lo (0#m)).getLsbD i =
      (if lo ≤ i ∧ i-lo < m then false else x.getLsbD i) := by
  simp only [Bits.splice, Bits.slice, Bits.zext, BitVec.getLsbD_xor,
    BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_zero]
  by_cases h : i < lo
  · have hn : ¬ lo ≤ i := by omega
    simp [hi, h, hn]
  · have hl : lo ≤ i := by omega
    have hd : i-lo < n := by omega
    have ha : lo+(i-lo) = i := by omega
    by_cases hm : i-lo < m <;> simp [hi, h, hl, hd, ha, hm]

theorem clear_two_lanes (x : Bits 128) :
    setLanes x [(0,0#64),(1,0#64)] = 0#128 := by
  change (x.splice 0 (0#64)).splice 64 (0#64) = 0#128
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  rw [splice_zero_bit _ 64 i hi, splice_zero_bit _ 0 i hi]
  by_cases h : i < 64
  · have hn : ¬ 64 ≤ i := by omega
    simp [h, hn]
  · have hl : 64 ≤ i := by omega
    have hd : i-64 < 64 := by omega
    simp [hl, hd]

theorem clear_low256 (x : Bits 512) :
    (x.splice 0 (0#256)).slice 0 256 = 0#256 := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  have hn : i < 512 := by omega
  simp [Bits.slice, Bits.zext, hi, splice_zero_bit x 0 i hn]

theorem preserve_high256 (x : Bits 512) :
    (x.splice 0 (0#256)).slice 256 256 = x.slice 256 256 := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  have hn : 256+i < 512 := by omega
  have nh : ¬ 256+i < 256 := by omega
  simp [Bits.slice, Bits.zext, hi, splice_zero_bit x 0 (256+i) hn, nh]

theorem clear_all512 (x : Bits 512) : x.splice 0 (0#512) = 0#512 := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  rw [splice_zero_bit x 0 i hi]
  simp [hi]

theorem xor_lanes_zero (x : Bits 128) :
    zipLanes 64 (fun a b => a ^^^ b) x x = 0#128 := by
  have h : (fun i : Nat => x.lane 64 i ^^^ x.lane 64 i) = (fun _ => 0#64) := by
    funext i
    simp
  rw [zipLanes, h]
  all_goals decide +kernel

-- Exact AST from the previously checked decoder witness.
def xorShape : Shape := .whole .vex .v128 .b64
def preLow128 (r : Regs) : Bits 128 := Bits.zext 128 (r.vec.get 0)
def rawXor (r : Regs) : Bits 128 :=
  zipLanes 64 (fun a b => a ^^^ b) (preLow128 r) (Bits.zext 128 (preLow128 r))

theorem xor_raw_zero (r : Regs) : rawXor r = 0#128 := by
  simpa only [rawXor, Bits.zext, BitVec.setWidth_eq] using xor_lanes_zero (preLow128 r)

-- VEX writes at most the enabled portion of the upstream 512-bit bank.
def xorPost (r : Regs) : Regs :=
  { r with vec := r.vec.set 0 ((r.vec.get 0).splice 0
    (Bits.zext (if r.xcr0.zmmHi256 then 512 else 256) (0#512))) }

theorem xor_exec_to_lanes (cpu : CpuModel) (r : Regs) :
    Sem.run xorExpected.exec cpu r =
    Sem.run (writeLanes xorShape 0 (rawXor r)) cpu r := by
  rfl

theorem zero_lanes_to_write (cpu : CpuModel) (r : Regs) :
    Sem.run (writeLanes xorShape 0 (0#128)) cpu r =
    Sem.run (writeVec .vex 0 (0#128)) cpu r := by
  change Sem.run (writeVec .vex 0 (Bits.zext 128
    (setLanes (preLow128 r) [(0,0#64),(1,0#64)]))) cpu r = _
  rw [clear_two_lanes]
  all_goals rfl

theorem zero_write_to_post (cpu : CpuModel) (r : Regs) :
    Sem.run (writeVec .vex 0 (0#128)) cpu r = .ret (xorPost r) := by
  rfl

theorem xor_exec (cpu : CpuModel) (r : Regs) :
    Sem.run xorExpected.exec cpu r = .ret (xorPost r) := by
  rw [xor_exec_to_lanes, xor_raw_zero, zero_lanes_to_write, zero_write_to_post]

def decodedExec (bs : List Byte) (cpu : CpuModel) (r : Regs) : Option (Prog Regs) :=
  (decodeBytes dialect bs).map (fun i => Sem.run i.exec cpu r)

theorem exact_xor_exec (cpu : CpuModel) (r : Regs) :
    decodedExec fixedXor cpu r = some (.ret (xorPost r)) := by
  simp only [decodedExec, xor_exact, Option.map, xor_exec]

theorem xor_low256 (r : Regs) : ((xorPost r).vec.get 0).slice 0 256 = 0#256 := by
  cases h : r.xcr0.zmmHi256
  · simpa [xorPost, Table.get_set, h] using clear_low256 (r.vec.get 0)
  · simpa [xorPost, Table.get_set, h] using
      congrArg (fun x : Bits 512 => x.slice 0 256) (clear_all512 (r.vec.get 0))

theorem xor_disabled_high (r : Regs) (h : r.xcr0.zmmHi256 = false) :
    ((xorPost r).vec.get 0).slice 256 256 = (r.vec.get 0).slice 256 256 := by
  simpa [xorPost, Table.get_set, h] using preserve_high256 (r.vec.get 0)

theorem xor_enabled_high (r : Regs) (h : r.xcr0.zmmHi256 = true) :
    (xorPost r).vec.get 0 = 0#512 := by
  simpa [xorPost, Table.get_set, h] using clear_all512 (r.vec.get 0)

theorem xor_other_vector (r : Regs) (v : VReg) (h : v ≠ 0) :
    (xorPost r).vec.get v = r.vec.get v := by
  simp [xorPost, Table.get_set, h]

theorem xor_frame (r : Regs) :
    (xorPost r).gpr = r.gpr ∧ (xorPost r).rip = r.rip ∧
    (xorPost r).flags = r.flags ∧ (xorPost r).mxcsr = r.mxcsr ∧
    (xorPost r).mask = r.mask ∧ (xorPost r).system = r.system ∧
    (xorPost r).hidden = r.hidden := by
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

-- Architectural body/dispatch, not the fetch, trap and paging cycle.
def readyState (r : Regs) : Regs :=
  { r with cr4.osxsave := true, cr4.osfxsr := true,
    cr0.em := false, cr0.ts := false, xcr0.sse := true, xcr0.avx := true }

theorem ready_guard (cpu : CpuModel) (r : Regs) :
    requireSimd .vex ⟨cpu, readyState r⟩ (readyState r) =
      .ret ((),readyState r) := by rfl

theorem dispatch_if_enter (cpu : CpuModel) (r : Regs)
    (h : requireSimd .vex ⟨cpu,r⟩ r = .ret ((),r)) :
    Sem.run xorExpected.dispatch cpu r = .ret (xorPost r) := by
  change ((requireSimd .vex ⟨cpu,r⟩ r).bind
    (fun x => xorExpected.exec ⟨cpu,r⟩ x.2)).bind (fun x => .ret x.2) = _
  rw [h]
  all_goals exact xor_exec cpu r

theorem ready_dispatch (cpu : CpuModel) (r : Regs) :
    Sem.run xorExpected.dispatch cpu (readyState r) = .ret (xorPost (readyState r)) :=
  dispatch_if_enter cpu (readyState r) (ready_guard cpu r)

def disabledState (r : Regs) : Regs := { readyState r with xcr0.avx := false }
def tsState (r : Regs) : Regs := { readyState r with cr0.ts := true }

theorem disabled_dispatch (cpu : CpuModel) (r : Regs) :
    Sem.run xorExpected.dispatch cpu (disabledState r) = .exit (.raise .invalidOpcode) := by rfl

theorem ts_dispatch (cpu : CpuModel) (r : Regs) :
    Sem.run xorExpected.dispatch cpu (tsState r) = .exit (.raise .deviceNotAvailable) := by rfl

#print axioms splice_zero_bit
#print axioms clear_two_lanes
#print axioms clear_low256
#print axioms preserve_high256
#print axioms clear_all512
#print axioms xor_lanes_zero
#print axioms xor_raw_zero
#print axioms xor_exec_to_lanes
#print axioms zero_lanes_to_write
#print axioms zero_write_to_post
#print axioms xor_exec
#print axioms exact_xor_exec
#print axioms xor_low256
#print axioms xor_disabled_high
#print axioms xor_enabled_high
#print axioms xor_other_vector
#print axioms xor_frame
#print axioms ready_guard
#print axioms dispatch_if_enter
#print axioms ready_dispatch
#print axioms disabled_dispatch
#print axioms ts_dispatch
end Formal0204
