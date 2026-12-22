import RetABI

namespace Formal0109
open AVX07R502 AVX07R503 AVX07R504 Formal0103 Formal0104 Formal0105 Formal0106 Formal0107 Formal0108
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

-- Separate source and native states: memory addresses may be relocated.
structure IRInput where
  mem : Allocation
  ptr : Pointer
  arg : String → Nat → Word
structure NativeInput where
  cpu : CPU
  call : CallFrame

def pre (s : IRInput) (m : NativeInput) : Prop :=
  sourcePre s.mem s.ptr ∧ ABIEntry m.cpu m.call ∧
  byteAgree s.mem.bytes m.cpu.mem.bytes s.ptr.addr m.cpu.rdi.addr

def sourceObs (s : IRInput) : Obs Output → Prop :=
  irObs true pickSrc (wordMap s.mem.bytes s.ptr.addr) s.arg

def machineObs (bs : List Nat) (m : NativeInput) : Obs Output → Prop :=
  returnedObs m.cpu m.call bs

-- Explicit successful return with the actual ABI postcondition (not True).
def post (bs : List Nat) (_s : IRInput) (m : NativeInput) (v : Output) : Prop :=
  ∃ r, runCall m.cpu m.call bs = some r ∧ ABIExit m.cpu m.call r ∧ r.core.ymm0 = v

def demoIR : IRInput := ⟨sampleAllocation, samplePtr, fun _ _ => 0⟩
def demoNative : NativeInput := ⟨demoCPU, demoCall⟩

-- Prove the index equality first; avoid the large definitional change at the relocated address.
set_option maxRecDepth 32768 in
theorem relocated_pre : pre demoIR demoNative := by
  refine ⟨nonempty_memory_domain, demo_abi_entry, ?_⟩
  intro i hi
  have haddr : 0+i = 4096+i-4096 := by omega
  simpa only [demoIR, demoNative, sampleAllocation, samplePtr, demoCPU, demoSource] using
    (congrArg tags haddr)

theorem distinct_bases : demoIR.ptr.addr ≠ demoNative.cpu.rdi.addr := by decide

theorem pre_nonempty : ∃ s m, pre s m := ⟨demoIR,demoNative,relocated_pre⟩

theorem source_access_valid (s : IRInput) (m : NativeInput) (h : pre s m) :
    accessOK pickSrc s.ptr.addr s.mem.lo s.mem.hi := by
  unfold accessOK
  rw [pick_symbolic]
  exact source_access s.mem s.ptr h.1

theorem related_loaded_quad (s : IRInput) (m : NativeInput) (h : pre s m) :
    quadAt s.mem.bytes s.ptr.addr 48 = quadAt m.cpu.mem.bytes m.cpu.rdi.addr 48 :=
  matching_quad _ _ _ _ h.2.2

theorem fixed_related_execution (s : IRInput) (m : NativeInput) (h : pre s m) :
    ∃ r, runCall m.cpu m.call fixed_bin_code = some r ∧ ABIExit m.cpu m.call r ∧
      r.core.ymm0 = addQuad (quadAt s.mem.bytes s.ptr.addr 48) := by
  rw [fixed_bin_bytes]
  obtain ⟨r, hr, ha, hv⟩ := fixed_return_total m.cpu m.call h.2.1
  exact ⟨r,hr,ha,hv.trans (congrArg addQuad (related_loaded_quad s m h).symm)⟩

theorem fixed_related_refinement (s : IRInput) (m : NativeInput) (h : pre s m) :
    Refines (sourceObs s) (machineObs fixed_bin_code m) (post fixed_bin_code s m) := by
  obtain ⟨r,hr,ha,hv⟩ := fixed_related_execution s m h
  have hs : sourceObs s (.ret r.core.ymm0) := by
    change support true pickSrc (wordMap s.mem.bytes s.ptr.addr) s.arg r.core.ymm0
    rw [hv]
    exact exact_source_value_witness (wordMap s.mem.bytes s.ptr.addr) s.arg
  constructor
  · exact ⟨r.core.ymm0,r,hr,rfl⟩
  · intro o ho
    cases o with
    | ret v =>
      obtain ⟨u,hu,huv⟩ := ho
      have hh : r = u := Option.some.inj (hr.symm.trans hu)
      subst u
      subst v
      exact ⟨hs,_,rfl,⟨r,hr,ha,rfl⟩⟩
    | fault => exact False.elim ho
    | ub => exact False.elim ho
    | diverge => exact False.elim ho

-- Exact linked body, nonempty domain, progress, return value plus ABI.
theorem fixed_end_to_end :
    EndToEnd pre sourceObs (machineObs fixed_bin_code) (post fixed_bin_code) :=
  ⟨pre_nonempty,fixed_related_refinement⟩

theorem fixed_all_returns_abi (s : IRInput) (m : NativeInput) (h : pre s m)
    (r : Returned) (hr : runCall m.cpu m.call fixed_bin_code = some r) :
    ABIExit m.cpu m.call r := by
  rw [fixed_bin_bytes] at hr
  exact fixed_return_abi m.cpu m.call h.2.1 r hr

-- The IR's first lane has a unique non-NaN result; derive independently
-- from the IR support relation, not from inequality of two machine runs.
theorem source_first_non_nan (s : IRInput) (v : Output)
    (hn : isNaNBits (wordMap s.mem.bytes s.ptr.addr 48) = false)
    (h : sourceObs s (.ret v)) :
    v.1 = normalOut (wordMap s.mem.bytes s.ptr.addr 48) := by
  change support true pickSrc (wordMap s.mem.bytes s.ptr.addr) s.arg v at h
  have hb : ∃ (g : Preferred) (n0 n1 n2 n3 : NaNBits),
      sourceBehavior g (wordMap s.mem.bytes s.ptr.addr 48)
        (wordMap s.mem.bytes s.ptr.addr 56) (wordMap s.mem.bytes s.ptr.addr 64)
        (wordMap s.mem.bytes s.ptr.addr 72) n0 n1 n2 n3 v := by
    simpa [support,pick_symbolic,forwardSrc_run,wordOf] using h
  obtain ⟨g,n0,n1,n2,n3,c0,c1,c2,c3,ha0,ha1,ha2,ha3,hev⟩ := hb
  have he := congrArg Prod.fst hev
  change sourceFP (wordMap s.mem.bytes s.ptr.addr 48) g n0 c0 = v.1 at he
  simpa [sourceFP,hn] using he.symm

theorem defective_source_counterexample :
    ∃ r, runCall demoNative.cpu demoNative.call defective_bin_code = some r ∧
      ABIExit demoNative.cpu demoNative.call r ∧ ¬ sourceObs demoIR (.ret r.core.ymm0) := by
  obtain ⟨r,hr,ha,hv⟩ := defective_return_total demoCPU demoCall demo_abi_entry
  refine ⟨r,?_,ha,?_⟩
  · rw [defective_bin_bytes]
    exact hr
  · intro hs
    have hq : quadAt demoCPU.mem.bytes demoCPU.rdi.addr 32 = ((5 : Word),6,7,8) := by decide
    have h5 : r.core.ymm0.1 = (5 : Word) := by
      rw [hv,hq] <;> decide
    have hn : isNaNBits (wordMap demoIR.mem.bytes demoIR.ptr.addr 48) = false := by decide
    have h7 : normalOut (wordMap demoIR.mem.bytes demoIR.ptr.addr 48) = (7 : Word) := by decide
    have he := (source_first_non_nan demoIR r.core.ymm0 hn hs).trans h7
    exact (by decide : (5 : Word) ≠ 7) (h5.symm.trans he)

theorem defective_not_end_to_end :
    ¬ EndToEnd pre sourceObs (machineObs defective_bin_code) (post defective_bin_code) := by
  intro h
  obtain ⟨r,hr,_,hbad⟩ := defective_source_counterexample
  have hm : machineObs defective_bin_code demoNative (.ret r.core.ymm0) := ⟨r,hr,rfl⟩
  exact hbad ((h.2 demoIR demoNative relocated_pre).2 _ hm).1

#print axioms relocated_pre
#print axioms distinct_bases
#print axioms pre_nonempty
#print axioms source_access_valid
#print axioms related_loaded_quad
#print axioms fixed_related_execution
#print axioms fixed_related_refinement
#print axioms fixed_end_to_end
#print axioms fixed_all_returns_abi
#print axioms source_first_non_nan
#print axioms defective_source_counterexample
#print axioms defective_not_end_to_end
end Formal0109
