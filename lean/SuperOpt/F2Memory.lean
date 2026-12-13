namespace SuperOpt.F2Memory

abbrev F2 := Bool
abbrev F2Vec (n : Nat) := Fin n → F2
abbrev F2Matrix (rows cols : Nat) := Fin rows → Fin cols → F2

def vecAdd {n : Nat} (a b : F2Vec n) : F2Vec n :=
  fun i => xor (a i) (b i)

def dotF2 : {n : Nat} → F2Vec n → F2Vec n → F2
  | 0, _, _ => false
  | _ + 1, a, b => xor (a 0 && b 0) (dotF2 (fun i => a i.succ) (fun i => b i.succ))

def mulVec {rows cols : Nat} (M : F2Matrix rows cols) (x : F2Vec cols) : F2Vec rows :=
  fun r => dotF2 (M r) x

def matMul {r k c : Nat} (A : F2Matrix r k) (B : F2Matrix k c) : F2Matrix r c :=
  fun i j => dotF2 (A i) (fun t => B t j)

structure F2LinearLayout (n m_t m_e : Nat) where
  L_thread : F2Matrix n m_t
  L_elem   : F2Matrix n m_e

def F2LinearLayout.bitAddr {n m_t m_e : Nat} (layout : F2LinearLayout n m_t m_e)
    (u : F2Vec m_t) (v : F2Vec m_e) : F2Vec n :=
  vecAdd (mulVec layout.L_thread u) (mulVec layout.L_elem v)

def wordProjectionMatrix (k_W n_out : Nat) : F2Matrix n_out (k_W + n_out) :=
  fun row col => decide (col.val = k_W + row.val)

def F2LinearLayout.wordAddr {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (u : F2Vec m_t) (v : F2Vec m_e) : F2Vec n_out :=
  mulVec (wordProjectionMatrix k_W n_out) (layout.bitAddr u v)

def F2LinearLayout.isRMWRaceFree {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e) : Prop :=
  ∀ (u₁ u₂ : F2Vec m_t) (v₁ v₂ : F2Vec m_e),
    layout.wordAddr u₁ v₁ = layout.wordAddr u₂ v₂ → u₁ = u₂

def F2LinearLayout.satisfiesAlgebraicCriterion {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e) : Prop :=
  let PT := matMul (wordProjectionMatrix k_W n_out) layout.L_thread
  let PE := matMul (wordProjectionMatrix k_W n_out) layout.L_elem
  ∀ (du : F2Vec m_t) (dv : F2Vec m_e),
    mulVec PT du = mulVec PE dv → du = (fun _ => false)

theorem dotF2_zero_right : {n : Nat} → (a : F2Vec n) → dotF2 a (fun _ => false) = false
  | 0, _ => rfl
  | _ + 1, a => by
    dsimp [dotF2]
    rw [dotF2_zero_right (fun i => a i.succ)]
    cases (a 0) <;> rfl

theorem dotF2_zero_left : {n : Nat} → (b : F2Vec n) → dotF2 (fun _ => false) b = false
  | 0, _ => rfl
  | _ + 1, b => by
    dsimp [dotF2]
    rw [dotF2_zero_left (fun i => b i.succ)]
    rfl

theorem dotF2_add_right : {n : Nat} → (a x y : F2Vec n) →
    dotF2 a (vecAdd x y) = xor (dotF2 a x) (dotF2 a y)
  | 0, _, _, _ => rfl
  | _ + 1, a, x, y => by
    have h_rec := dotF2_add_right (fun i => a i.succ) (fun i => x i.succ) (fun i => y i.succ)
    dsimp [dotF2]
    change xor (a 0 && vecAdd x y 0) (dotF2 (fun i => a i.succ) (vecAdd (fun i => x i.succ) (fun i => y i.succ))) = _
    rw [h_rec]
    dsimp [vecAdd]
    cases (a 0) <;> cases (x 0) <;> cases (y 0) <;>
    cases (dotF2 (fun i => a i.succ) (fun i => x i.succ)) <;>
    cases (dotF2 (fun i => a i.succ) (fun i => y i.succ)) <;> rfl

theorem dotF2_add_left : {n : Nat} → (a b x : F2Vec n) →
    dotF2 (vecAdd a b) x = xor (dotF2 a x) (dotF2 b x)
  | 0, _, _, _ => rfl
  | _ + 1, a, b, x => by
    have h_rec := dotF2_add_left (fun i => a i.succ) (fun i => b i.succ) (fun i => x i.succ)
    dsimp [dotF2]
    change xor (vecAdd a b 0 && x 0) (dotF2 (vecAdd (fun i => a i.succ) (fun i => b i.succ)) (fun i => x i.succ)) = _
    rw [h_rec]
    dsimp [vecAdd]
    cases (a 0) <;> cases (b 0) <;> cases (x 0) <;>
    cases (dotF2 (fun i => a i.succ) (fun i => x i.succ)) <;>
    cases (dotF2 (fun i => b i.succ) (fun i => x i.succ)) <;> rfl

theorem mulVec_vecAdd {rows cols : Nat} (M : F2Matrix rows cols) (x y : F2Vec cols) :
    mulVec M (vecAdd x y) = vecAdd (mulVec M x) (mulVec M y) := by
  funext r
  exact dotF2_add_right (M r) x y

theorem dotF2_scale_left : {c : Nat} → (s : F2) → (row : F2Vec c) → (x : F2Vec c) →
    dotF2 (fun j => s && row j) x = (s && dotF2 row x)
  | 0, s, _, _ => by cases s <;> rfl
  | _ + 1, s, row, x => by
    dsimp [dotF2]
    rw [dotF2_scale_left s (fun i => row i.succ) (fun i => x i.succ)]
    cases s <;> cases (row 0) <;> cases (x 0) <;>
    cases (dotF2 (fun i => row i.succ) (fun i => x i.succ)) <;> rfl

theorem dotF2_matMul : {k c : Nat} → (a : F2Vec k) → (B : F2Matrix k c) → (x : F2Vec c) →
    dotF2 (fun j => dotF2 a (fun t => B t j)) x = dotF2 a (mulVec B x)
  | 0, _, _, _, _ => by
    dsimp [dotF2, mulVec]
    exact dotF2_zero_left _
  | _ + 1, _, a, B, x => by
    dsimp [dotF2]
    have h_eq : (fun j => (a 0 && B 0 j) ^^ dotF2 (fun i => a i.succ) (fun t => B t.succ j)) =
                vecAdd (fun j => a 0 && B 0 j) (fun j => dotF2 (fun i => a i.succ) (fun t => B t.succ j)) := rfl
    rw [h_eq, dotF2_add_left, dotF2_scale_left, dotF2_matMul (fun i => a i.succ) (fun t => B t.succ) x]
    rfl

theorem matMul_mulVec {r k c : Nat} (A : F2Matrix r k) (B : F2Matrix k c) (x : F2Vec c) :
    mulVec (matMul A B) x = mulVec A (mulVec B x) := by
  funext i
  exact dotF2_matMul (A i) B x

theorem wordAddr_decomp {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (u : F2Vec m_t) (v : F2Vec m_e) :
    layout.wordAddr u v =
      vecAdd (mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_thread) u)
             (mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_elem) v) := by
  dsimp [F2LinearLayout.wordAddr, F2LinearLayout.bitAddr]
  rw [mulVec_vecAdd, matMul_mulVec, matMul_mulVec]

theorem f2_algebraic_criterion_iff_rmw_free {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e) :
    layout.satisfiesAlgebraicCriterion ↔ layout.isRMWRaceFree := by
  let P := wordProjectionMatrix k_W n_out
  let PT := matMul P layout.L_thread
  let PE := matMul P layout.L_elem
  constructor
  · intro h_alg u₁ u₂ v₁ v₂ h_eq
    rw [wordAddr_decomp, wordAddr_decomp] at h_eq
    have h_diff : mulVec PT (vecAdd u₁ u₂) = mulVec PE (vecAdd v₁ v₂) := by
      rw [mulVec_vecAdd, mulVec_vecAdd]
      funext i
      have hi := congrFun h_eq i
      dsimp [PT, PE, P, vecAdd] at hi ⊢
      revert hi
      generalize mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_thread) u₁ i = a1
      generalize mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_elem) v₁ i = b1
      generalize mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_thread) u₂ i = a2
      generalize mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_elem) v₂ i = b2
      cases a1 <;> cases b1 <;> cases a2 <;> cases b2 <;> decide
    have h_zero := h_alg (vecAdd u₁ u₂) (vecAdd v₁ v₂) h_diff
    funext idx
    have hz := congrFun h_zero idx
    dsimp [vecAdd] at hz
    revert hz
    generalize u₁ idx = x1
    generalize u₂ idx = x2
    cases x1 <;> cases x2 <;> decide
  · intro h_race du dv h_ker
    have h_eq : layout.wordAddr du (fun _ => false) = layout.wordAddr (fun _ => false) dv := by
      rw [wordAddr_decomp, wordAddr_decomp]
      funext i
      have hk := congrFun h_ker i
      have hz_e : mulVec PE (fun _ => false) i = false := dotF2_zero_right (PE i)
      have hz_t : mulVec PT (fun _ => false) i = false := dotF2_zero_right (PT i)
      dsimp [PT, PE, P, vecAdd] at hk hz_e hz_t ⊢
      rw [hk, hz_e, hz_t]
      cases (mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_elem) dv i) <;> rfl
    exact h_race du (fun _ => false) (fun _ => false) dv h_eq

end SuperOpt.F2Memory

namespace SuperOpt.F2Memory

def consF2 {n : Nat} (hd : F2) (tl : F2Vec n) : F2Vec (n + 1) :=
  fun i => if h : i.val = 0 then hd else tl ⟨i.val - 1, by omega⟩

theorem consF2_zero {n : Nat} (hd : F2) (tl : F2Vec n) : consF2 hd tl 0 = hd := rfl

theorem consF2_succ {n : Nat} (hd : F2) (tl : F2Vec n) (j : Fin n) :
    consF2 hd tl j.succ = tl j := rfl

def vecEqb : {n : Nat} → F2Vec n → F2Vec n → Bool
  | 0, _, _ => true
  | _ + 1, a, b => (a 0 == b 0) && vecEqb (fun i => a i.succ) (fun i => b i.succ)

theorem vecEqb_iff_eq : {n : Nat} → (a b : F2Vec n) → vecEqb a b = true ↔ a = b
  | 0, a, b => by
    constructor
    · intro _; funext i; exact Fin.elim0 i
    · intro _; rfl
  | _ + 1, a, b => by
    dsimp [vecEqb]
    rw [Bool.and_eq_true, beq_iff_eq, vecEqb_iff_eq]
    constructor
    · rintro ⟨h0, htail⟩
      funext i
      cases i using Fin.cases with
      | zero => exact h0
      | succ j => exact congrFun htail j
    · intro h
      exact ⟨congrFun h 0, funext (fun j => congrFun h j.succ)⟩

def forallF2Vec : (n : Nat) → (F2Vec n → Bool) → Bool
  | 0, p => p (fun i => Fin.elim0 i)
  | n + 1, p =>
      forallF2Vec n (fun tail => p (consF2 false tail)) &&
      forallF2Vec n (fun tail => p (consF2 true tail))

theorem forallF2Vec_iff : (n : Nat) → (p : F2Vec n → Bool) →
    forallF2Vec n p = true ↔ ∀ v : F2Vec n, p v = true
  | 0, p => by
    dsimp [forallF2Vec]
    constructor
    · intro h v
      have hv : v = (fun i => Fin.elim0 i) := by funext i; exact Fin.elim0 i
      rw [hv]; exact h
    · intro h; exact h _
  | n + 1, p => by
    dsimp [forallF2Vec]
    rw [Bool.and_eq_true, forallF2Vec_iff n, forallF2Vec_iff n]
    constructor
    · rintro ⟨hf, ht⟩ v
      have hv : v = consF2 (v 0) (fun i => v i.succ) := by
        funext i
        cases i using Fin.cases with
        | zero => rfl
        | succ j => rfl
      rw [hv]
      cases (v 0)
      · exact hf (fun i => v i.succ)
      · exact ht (fun i => v i.succ)
    · intro h
      exact ⟨fun tail => h (consF2 false tail), fun tail => h (consF2 true tail)⟩

def F2LinearLayout.checkAlgebraicCriterion {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e) : Bool :=
  let PT := matMul (wordProjectionMatrix k_W n_out) layout.L_thread
  let PE := matMul (wordProjectionMatrix k_W n_out) layout.L_elem
  forallF2Vec m_t (fun du =>
    forallF2Vec m_e (fun dv =>
      !(vecEqb (mulVec PT du) (mulVec PE dv)) || vecEqb du (fun _ => false)))

theorem checkAlgebraicCriterion_sound {k_W n_out m_t m_e : Nat}
    (layout : F2LinearLayout (k_W + n_out) m_t m_e)
    (h : layout.checkAlgebraicCriterion = true) :
    layout.satisfiesAlgebraicCriterion := by
  dsimp [F2LinearLayout.checkAlgebraicCriterion] at h
  rw [forallF2Vec_iff] at h
  intro du dv h_eq
  have h1 := h du
  rw [forallF2Vec_iff] at h1
  have h2 := h1 dv
  rw [Bool.or_eq_true, Bool.not_eq_true', vecEqb_iff_eq] at h2
  cases h2 with
  | inl h_false =>
    have h_true : vecEqb (mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_thread) du)
                         (mulVec (matMul (wordProjectionMatrix k_W n_out) layout.L_elem) dv) = true :=
      (vecEqb_iff_eq _ _).mpr h_eq
    rw [h_false] at h_true
    cases h_true
  | inr h_zero => exact h_zero

end SuperOpt.F2Memory
