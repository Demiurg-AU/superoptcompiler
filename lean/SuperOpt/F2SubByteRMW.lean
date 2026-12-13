import SuperOpt.F2Memory

namespace SuperOpt.F2SubByteRMW

open SuperOpt.F2Memory

/-- Дескриптор суббайтового доступа к памяти (MCR-NEW-001, IR-REV-017, IR-REV-018) -/
structure SubByteAccessOp (m_t m_e : Nat) where
  thread : F2Vec m_t
  elem : F2Vec m_e
  active : Bool
  isWrite : Bool
  atomicWithHardwareMask : Bool
  epoch : Nat

/-- Предикат фактической суббайтовой RMW-гонки: учитывает активность потоков,
    различие потоков, эпоху синхронизации happens-before, направление доступа (R/W),
    аппаратную маскированную атомарность и попадание в одно машинное слово. -/
def hasSubByteRMWHazard {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (op₁ op₂ : SubByteAccessOp m_t m_e) : Prop :=
  op₁.active = true ∧
  op₂.active = true ∧
  op₁.thread ≠ op₂.thread ∧
  op₁.epoch = op₂.epoch ∧
  (op₁.isWrite = true ∨ op₂.isWrite = true) ∧
  ¬ (op₁.atomicWithHardwareMask = true ∧ op₂.atomicWithHardwareMask = true) ∧
  layout.wordAddr op₁.thread op₁.elem = layout.wordAddr op₂.thread op₂.elem

/-- Теорема 1 (HYP-RMW-F2-001-R1, достаточность алгебраического критерия):
    Если раскладка удовлетворяет ker(PL) ⊆ ker(T) (satisfiesAlgebraicCriterion),
    то RMW-гонка невозможна ни для каких двух операций доступа. -/
theorem algebraic_criterion_implies_no_subbyte_rmw_hazard {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (h_alg : layout.satisfiesAlgebraicCriterion)
    (op₁ op₂ : SubByteAccessOp m_t m_e) :
    ¬ hasSubByteRMWHazard layout op₁ op₂ := by
  intro h_haz
  rcases h_haz with ⟨_, _, h_diff_thread, _, _, _, h_same_word⟩
  have h_race_free : layout.isRMWRaceFree :=
    (f2_algebraic_criterion_iff_rmw_free layout).mp h_alg
  have h_eq_thread : op₁.thread = op₂.thread :=
    h_race_free op₁.thread op₂.thread op₁.elem op₂.elem h_same_word
  exact h_diff_thread h_eq_thread

/-- Вычислимая проверка пары операций на отсутствие RMW-гонки -/
def checkPairRMWSafe {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (op₁ op₂ : SubByteAccessOp m_t m_e) : Bool :=
  !(op₁.active && op₂.active) ||
  vecEqb op₁.thread op₂.thread ||
  (op₁.epoch != op₂.epoch) ||
  !(op₁.isWrite || op₂.isWrite) ||
  (op₁.atomicWithHardwareMask && op₂.atomicWithHardwareMask) ||
  !(vecEqb (layout.wordAddr op₁.thread op₁.elem) (layout.wordAddr op₂.thread op₂.elem))

/-- Теорема 2 (HYP-RMW-F2-001-R1, точность операционной проверки):
    Если checkPairRMWSafe возвращает true, фактическая RMW-гонка исключена
    даже при совместном размещении суббайтовых элементов в одном машинном слове. -/
theorem checkPairRMWSafe_sound {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (op₁ op₂ : SubByteAccessOp m_t m_e)
    (h_ok : checkPairRMWSafe layout op₁ op₂ = true) :
    ¬ hasSubByteRMWHazard layout op₁ op₂ := by
  intro h_haz
  rcases h_haz with ⟨h_a1, h_a2, h_neq_t, h_ep, h_wr, h_no_atom, h_word⟩
  dsimp [checkPairRMWSafe] at h_ok
  have h_t_false : vecEqb op₁.thread op₂.thread = false := by
    cases h_eq : vecEqb op₁.thread op₂.thread
    · rfl
    · exact absurd ((vecEqb_iff_eq op₁.thread op₂.thread).mp h_eq) h_neq_t
  have h_w_true : vecEqb (layout.wordAddr op₁.thread op₁.elem) (layout.wordAddr op₂.thread op₂.elem) = true :=
    (vecEqb_iff_eq _ _).mpr h_word
  rw [h_a1, h_a2, h_t_false, h_ep, h_w_true] at h_ok
  simp at h_ok
  rcases h_ok with h_not_wr | ⟨h_at1, h_at2⟩
  · rcases h_wr with hw1 | hw2
    · simp [hw1] at h_not_wr
    · simp [hw2] at h_not_wr
  · exact h_no_atom ⟨h_at1, h_at2⟩

end SuperOpt.F2SubByteRMW
