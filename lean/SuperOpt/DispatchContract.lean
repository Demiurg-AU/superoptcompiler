/-
PORT-X2: proof-carrying dispatch.

Lean model of runtime/hw/contracts.py:satisfies and of the selection rule in
runtime/hw/dispatch.py. The Python implementation is tied to this model by an
exhaustive differential test (tests/test_portx_dispatch_lean_bridge.py) over a finite
domain of contracts; the theorems below hold for all contracts.

Machine-checked properties
* `sat_refl`   : every resolved contract satisfies itself
* `sat_trans`  : "not weaker than" is transitive  (=> `sat` is a preorder)
* `elig_mono`  : more enabled hardware features never make an eligible kernel ineligible
* `select_*`   : the selected kernel is eligible, every kernel before it is not,
                 and a refusal means no kernel in the order is eligible
* `forced_*`   : a forced backend is returned only if it is registered and eligible
-/
namespace SuperOpt.Dispatch

inductive Mode where
  | cross | backend | proven | estimated | unverified | unresolved
  deriving DecidableEq, Repr

structure Contract where
  mode  : Mode
  cross : List Nat := []
  eps   : Nat := 0
  ref   : Nat := 0
  deriving DecidableEq, Repr

def boundRank : Mode → Nat
  | .proven => 2
  | .estimated => 1
  | _ => 0

def isBounded (m : Mode) : Bool := m == .proven || m == .estimated

/-- Mirrors `runtime.hw.contracts.satisfies(have, want)[0]`. -/
def sat (h w : Contract) : Bool :=
  match w.mode with
  | .unverified => true
  | .unresolved => false
  | .cross      => h.mode == .cross && w.cross.all (fun x => h.cross.contains x)
  | .backend    => h.mode == .cross || h.mode == .backend
  | .proven | .estimated =>
      if h.mode == .cross && h.cross.contains w.ref then true
      else isBounded h.mode && decide (boundRank w.mode ≤ boundRank h.mode)
             && h.ref == w.ref && decide (h.eps ≤ w.eps)

theorem sat_refl (c : Contract) (hc : c.mode ≠ .unresolved) : sat c c = true := by
  cases c with
  | mk m xs e r =>
    cases m <;> simp_all [sat, isBounded, boundRank, List.all_eq_true]

private theorem sub_trans {a b c : List Nat}
    (h1 : b.all (fun x => a.contains x) = true) (h2 : c.all (fun x => b.contains x) = true) :
    c.all (fun x => a.contains x) = true := by
  simp only [List.all_eq_true, List.contains_iff_mem] at *
  exact fun x hx => h1 x (h2 x hx)

private theorem mem_of_sub {a b : List Nat} {y : Nat}
    (h1 : b.all (fun x => a.contains x) = true) (h2 : b.contains y = true) : a.contains y = true := by
  simp only [List.all_eq_true, List.contains_iff_mem] at *
  exact h1 y h2

theorem sat_trans (a b c : Contract) (hab : sat a b = true) (hbc : sat b c = true) :
    sat a c = true := by
  cases a with | mk ma xa ea ra =>
  cases b with | mk mb xb eb rb =>
  cases c with | mk mc xc ec rc =>
  cases mc <;> cases mb <;> cases ma <;>
    simp_all [sat, isBounded, boundRank] <;>
    first
    | exact sub_trans hab hbc
    | exact mem_of_sub hab hbc
    | omega
    | (rcases hbc with h | h <;> simp_all <;> first | exact mem_of_sub hab h | omega)
    | (rcases hab with h | h <;> simp_all <;> omega)
    | skip

/-! Eligibility: the hardware part is monotone. -/

structure Kernel where
  isa         : List Nat
  contract    : Contract
  implemented : Bool

def elig (k : Kernel) (hw : List Nat) (want : Contract) : Bool :=
  k.isa.all (fun f => hw.contains f) && sat k.contract want && k.implemented

theorem elig_mono (k : Kernel) (hw hw' : List Nat) (want : Contract)
    (hsub : ∀ f, f ∈ hw → f ∈ hw') (h : elig k hw want = true) : elig k hw' want = true := by
  simp only [elig, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at *
  exact ⟨⟨fun f hf => hsub f (h.1.1 f hf), h.1.2⟩, h.2⟩

/-! Selection: first eligible kernel in a fixed order. -/

def select {α} (e : α → Bool) : List α → Option α
  | [] => none
  | k :: ks => if e k then some k else select e ks

theorem select_eligible {α} (e : α → Bool) :
    ∀ (o : List α) (k : α), select e o = some k → e k = true ∧ k ∈ o
  | [], _, h => by simp [select] at h
  | j :: js, k, h => by
    by_cases hj : e j = true
    · simp [select, hj] at h; subst h; exact ⟨hj, by simp⟩
    · simp [select, hj] at h
      have := select_eligible e js k h
      exact ⟨this.1, by simp [this.2]⟩

theorem select_first {α} (e : α → Bool) :
    ∀ (o : List α) (k : α), select e o = some k →
      ∃ pre post, o = pre ++ k :: post ∧ ∀ j ∈ pre, e j = false
  | [], _, h => by simp [select] at h
  | j :: js, k, h => by
    by_cases hj : e j = true
    · simp [select, hj] at h; subst h; exact ⟨[], js, by simp, by simp⟩
    · simp [select, hj] at h
      obtain ⟨pre, post, ho, hp⟩ := select_first e js k h
      refine ⟨j :: pre, post, by simp [ho], ?_⟩
      intro x hx
      simp at hx
      rcases hx with rfl | hx
      · simpa using hj
      · exact hp x hx

theorem select_none {α} (e : α → Bool) :
    ∀ (o : List α), select e o = none → ∀ k ∈ o, e k = false
  | [], _, k, hk => by simp at hk
  | j :: js, h, k, hk => by
    by_cases hj : e j = true
    · simp [select, hj] at h
    · simp [select, hj] at h
      simp at hk
      rcases hk with rfl | hk
      · simpa using hj
      · exact select_none e js h k hk

/-- SUPEROPT_BACKEND: only narrows the choice. -/
def selectForced {α} [DecidableEq α] (e : α → Bool) (registered : List α) (f : α) : Option α :=
  if f ∈ registered ∧ e f = true then some f else none

theorem forced_sound {α} [DecidableEq α] (e : α → Bool) (r : List α) (f k : α)
    (h : selectForced e r f = some k) : k = f ∧ f ∈ r ∧ e f = true := by
  unfold selectForced at h
  split at h
  · simp at h; subst h; rename_i hc; exact ⟨rfl, hc.1, hc.2⟩
  · simp at h

/-! Finite domain for the Python <-> Lean differential test. -/

def domain : List Contract :=
  [⟨.cross, [0, 1], 0, 0⟩, ⟨.cross, [0, 2], 0, 0⟩, ⟨.cross, [1, 2], 0, 0⟩, ⟨.cross, [0, 1, 2], 0, 0⟩,
   ⟨.backend, [], 0, 0⟩, ⟨.unverified, [], 0, 0⟩, ⟨.unresolved, [], 0, 0⟩] ++
  ([Mode.proven, Mode.estimated].flatMap fun m =>
    [0, 1, 2].flatMap fun e => [0, 1].map fun r => (⟨m, [], e, r⟩ : Contract))

/-- Row-major 0/1 matrix: entry (i, j) = sat domain[i] domain[j]. -/
def satTable : String :=
  String.intercalate "\n" (domain.map fun h =>
    String.ofList (domain.map fun w => if sat h w then '1' else '0'))

end SuperOpt.Dispatch
