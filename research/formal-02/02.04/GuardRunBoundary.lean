import StateChunk18

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

-- Generic sequencing. The body is a variable, and cannot unfold any
-- instruction, register update, lane operation or FP computation.
def sequenceWith (g k : Sem Unit) : Sem Unit := do
  g
  k

theorem guarded_run_ret (g k : Sem Unit) (cpu : CpuModel) (r : Regs)
    (h : g ⟨cpu,r⟩ r = .ret ((),r)) :
    Sem.run (sequenceWith g k) cpu r = Sem.run k cpu r := by
  let finish (p : Prog (Unit × Regs)) : Prog Regs :=
    (p.bind (fun x => k ⟨cpu,r⟩ x.2)).bind (fun x => .ret x.2)
  change finish (g ⟨cpu,r⟩ r) = _
  have hh : finish (g ⟨cpu,r⟩ r) = finish (.ret ((),r)) :=
    congrArg finish h
  exact hh

theorem guarded_run_raise (g k : Sem Unit) (cpu : CpuModel) (r : Regs)
    (e : Exception) (h : g ⟨cpu,r⟩ r = .exit (.raise e)) :
    Sem.run (sequenceWith g k) cpu r = .exit (.raise e) := by
  let finish (p : Prog (Unit × Regs)) : Prog Regs :=
    (p.bind (fun x => k ⟨cpu,r⟩ x.2)).bind (fun x => .ret x.2)
  change finish (g ⟨cpu,r⟩ r) = _
  have hh : finish (g ⟨cpu,r⟩ r) = finish (.exit (.raise e)) :=
    congrArg finish h
  exact hh

#print axioms guarded_run_ret
#print axioms guarded_run_raise
end Formal0204
