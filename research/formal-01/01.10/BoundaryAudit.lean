import EndToEnd

namespace Formal0110
open AVX07R502 AVX07R503 AVX07R504 Formal0103 Formal0104 Formal0105 Formal0106 Formal0107 Formal0108 Formal0109
set_option maxHeartbeats 1500000
set_option maxRecDepth 32768

-- Keep source definedness and the entire native ABI entry contract.
-- Weaken only cross-state memory agreement to the four observed words.
def selectedPre (s : IRInput) (m : NativeInput) : Prop :=
  sourcePre s.mem s.ptr ∧ ABIEntry m.cpu m.call ∧
  quadAt s.mem.bytes s.ptr.addr 48 = quadAt m.cpu.mem.bytes m.cpu.rdi.addr 48

def loosePre (s : IRInput) (m : NativeInput) : Prop :=
  sourcePre s.mem s.ptr ∧ ABIEntry m.cpu m.call

theorem full_implies_selected (s : IRInput) (m : NativeInput) (h : pre s m) :
    selectedPre s m :=
  ⟨h.1,h.2.1,related_loaded_quad s m h⟩

theorem selected_nonempty : ∃ s m, selectedPre s m :=
  ⟨demoIR,demoNative,full_implies_selected _ _ relocated_pre⟩

theorem selected_execution (s : IRInput) (m : NativeInput) (h : selectedPre s m) :
    ∃ r, runCall m.cpu m.call fixed_bin_code = some r ∧ ABIExit m.cpu m.call r ∧
      r.core.ymm0 = addQuad (quadAt s.mem.bytes s.ptr.addr 48) := by
  rw [fixed_bin_bytes]
  obtain ⟨r,hr,ha,hv⟩ := fixed_return_total m.cpu m.call h.2.1
  exact ⟨r,hr,ha,hv.trans (congrArg addQuad h.2.2.symm)⟩

theorem selected_refinement (s : IRInput) (m : NativeInput) (h : selectedPre s m) :
    Refines (sourceObs s) (machineObs fixed_bin_code m) (post fixed_bin_code s m) := by
  obtain ⟨r,hr,ha,hv⟩ := selected_execution s m h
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

theorem selected_end_to_end :
    EndToEnd selectedPre sourceObs (machineObs fixed_bin_code) (post fixed_bin_code) :=
  ⟨selected_nonempty,selected_refinement⟩

-- Change data values, not the allocation's permission or provenance metadata.
def withBytes (s : IRInput) (bs : Bytes) : IRInput :=
  { s with mem := { s.mem with bytes := bs } }

theorem replace_bytes_preserves_pre (s : IRInput) (bs : Bytes) :
    sourcePre (withBytes s bs).mem (withBytes s bs).ptr ↔ sourcePre s.mem s.ptr := by
  rfl

-- Byte 0 is read by the source but has no influence on the returned lanes.
def changedIR : IRInput := withBytes demoIR (fun a => if a = 0 then 0 else tags a)

theorem selected_strictly_weaker :
    selectedPre changedIR demoNative ∧ ¬ pre changedIR demoNative := by
  constructor
  · refine ⟨(replace_bytes_preserves_pre demoIR _).2 nonempty_memory_domain,
      demo_abi_entry,?_⟩
    decide
  · intro h
    have hne : changedIR.mem.bytes (changedIR.ptr.addr+0) ≠
        demoNative.cpu.mem.bytes (demoNative.cpu.rdi.addr+0) := by decide
    exact hne (h.2.2 0 (by decide))

-- Safety and ABI validity alone do not relate independent input memories.
def zeroIR : IRInput := withBytes demoIR (fun _ => 0)

theorem loose_pre_witness : loosePre zeroIR demoNative :=
  ⟨(replace_bytes_preserves_pre demoIR _).2 nonempty_memory_domain,demo_abi_entry⟩

theorem unrelated_memory_counterexample :
    ∃ r, runCall demoNative.cpu demoNative.call fixed_bin_code = some r ∧
      ABIExit demoNative.cpu demoNative.call r ∧ ¬ sourceObs zeroIR (.ret r.core.ymm0) := by
  obtain ⟨r,hr,ha,hv⟩ := fixed_return_total demoCPU demoCall demo_abi_entry
  refine ⟨r,?_,ha,?_⟩
  · rw [fixed_bin_bytes]
    exact hr
  · intro hs
    have hq : quadAt demoCPU.mem.bytes demoCPU.rdi.addr 48 = ((7 : Word),8,9,10) := by decide
    have h7 : r.core.ymm0.1 = (7 : Word) := by
      rw [hv,hq] <;> decide
    have hn : isNaNBits (wordMap zeroIR.mem.bytes zeroIR.ptr.addr 48) = false := by decide
    have hz : normalOut (wordMap zeroIR.mem.bytes zeroIR.ptr.addr 48) = (0 : Word) := by decide
    have he := (source_first_non_nan zeroIR r.core.ymm0 hn hs).trans hz
    exact (by decide : (7 : Word) ≠ 0) (h7.symm.trans he)

theorem loose_pre_not_end_to_end :
    ¬ EndToEnd loosePre sourceObs (machineObs fixed_bin_code) (post fixed_bin_code) := by
  intro h
  obtain ⟨r,hr,_,hbad⟩ := unrelated_memory_counterexample
  have hm : machineObs fixed_bin_code demoNative (.ret r.core.ymm0) := ⟨r,hr,rfl⟩
  exact hbad ((h.2 zeroIR demoNative loose_pre_witness).2 _ hm).1

-- The old defective body fails even on the stronger, related input domain.
theorem wrong_offset_retained :
    ¬ EndToEnd pre sourceObs (machineObs defective_bin_code) (post defective_bin_code) :=
  defective_not_end_to_end

theorem fixed_return_unique (m : NativeInput) (r u : Returned)
    (hr : runCall m.cpu m.call fixed_bin_code = some r)
    (hu : runCall m.cpu m.call fixed_bin_code = some u) : r = u :=
  Option.some.inj (hr.symm.trans hu)

-- These boundaries reject proof admission; they are not claims about
-- hardware fault delivery outside the modeled domain.
theorem selected_missing_source_byte (s : IRInput) (m : NativeInput) (j : Nat)
    (hj : j < 96)
    (hb : ¬ s.mem.readable (s.ptr.addr+j) ∨ ¬ s.mem.initialized (s.ptr.addr+j)) :
    ¬ selectedPre s m :=
  fun h => missing_byte_rejected s.mem s.ptr 96 j hj hb h.1.1

theorem selected_source_alignment (s : IRInput) (m : NativeInput)
    (ha : s.ptr.addr % 8 ≠ 0) : ¬ selectedPre s m :=
  fun h => ha h.1.2

theorem selected_foreign_token (s : IRInput) (m : NativeInput)
    (ht : s.ptr.token ≠ s.mem.token) : ¬ selectedPre s m :=
  fun h => foreign_token_rejected s.mem s.ptr 96 ht h.1.1

theorem selected_bad_mxcsr (s : IRInput) (m : NativeInput)
    (hm : ¬ mxOK (mxRaw m.cpu)) : ¬ selectedPre s m :=
  fun h => hm h.2.1.mx

theorem selected_bad_stack (s : IRInput) (m : NativeInput)
    (hb : ¬ validRead m.call.stack m.call.sp 8) : ¬ selectedPre s m :=
  fun h => hb h.2.1.stackRead

theorem selected_bad_continuation (s : IRInput) (m : NativeInput)
    (hb : returnWord m.call ≠ m.call.continuation) : ¬ selectedPre s m :=
  fun h => hb h.2.1.returnMatches

theorem selected_cet_excluded (s : IRInput) (m : NativeInput)
    (hb : m.call.cetOff ≠ true) : ¬ selectedPre s m :=
  fun h => hb h.2.1.noCET

theorem mutated_ret_no_model_execution (m : NativeInput) :
    runCall m.cpu m.call [197,249,87,192,197,253,88,71,48,194] = none :=
  unsupported_call_rejected _ _ _ wrong_ret_rejected

theorem mutated_base_no_model_execution (m : NativeInput) :
    runCall m.cpu m.call [197,249,87,192,197,253,88,70,48,195] = none :=
  unsupported_call_rejected _ _ _ wrong_base_rejected

theorem truncated_no_model_execution (m : NativeInput) (bs : List Nat)
    (h : bs.length ≠ 10) : runCall m.cpu m.call bs = none :=
  unsupported_call_rejected _ _ _ (rejected_wrong_length bs h)

#print axioms full_implies_selected
#print axioms selected_nonempty
#print axioms selected_execution
#print axioms selected_refinement
#print axioms selected_end_to_end
#print axioms replace_bytes_preserves_pre
#print axioms selected_strictly_weaker
#print axioms loose_pre_witness
#print axioms unrelated_memory_counterexample
#print axioms loose_pre_not_end_to_end
#print axioms wrong_offset_retained
#print axioms fixed_return_unique
#print axioms selected_missing_source_byte
#print axioms selected_source_alignment
#print axioms selected_foreign_token
#print axioms selected_bad_mxcsr
#print axioms selected_bad_stack
#print axioms selected_bad_continuation
#print axioms selected_cet_excluded
#print axioms mutated_ret_no_model_execution
#print axioms mutated_base_no_model_execution
#print axioms truncated_no_model_execution
end Formal0110
