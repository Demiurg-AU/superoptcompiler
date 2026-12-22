import RattleRead
import SharedFP64

namespace Formal020503Rattle
open X86
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

-- Magnitudes are in units of the least binary64 subnormal.
def units (e f : Nat) : Nat := (2^52 + f) * 2^(e-1)

theorem exact_round_div (s : Bool) (q b : Nat) (hb : 0 < b) :
    Ieee.roundDiv .nearest s (q*b) b = q := by
  have hd : q*b/b = q := Nat.mul_div_cancel q hb
  have hm : (q*b)%b = 0 := Nat.mul_mod_left q b
  simp [Ieee.roundDiv, hd, hm, Nat.ne_of_gt hb]

theorem normal_excess (e f : Nat) (he : 0 < e) (hf : f < 2^52) :
    Ieee.excess Ieee.double (units e f) 1 = e-1 := by
  let k := e-1
  let u := units e f
  have hp : 0 < 2^k := Nat.two_pow_pos k
  have hU : 0 < u := by
    change 0 < (2^52+f)*2^k
    exact Nat.mul_pos (by omega) hp
  have hl : 2^(52+k) ≤ u := by
    change 2^(52+k) ≤ (2^52+f)*2^k
    rw [Nat.pow_add]
    exact Nat.mul_le_mul_right _ (by omega)
  have hu : u < 2^(52+k+1) := by
    change (2^52+f)*2^k < 2^(52+k+1)
    rw [show 52+k+1 = 53+k by omega, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right (by omega) hp
  have hlog : Nat.log2 u = 52+k :=
    (Nat.log2_eq_iff (Nat.ne_of_gt hU)).2 ⟨hl,hu⟩
  change Nat.log2 (u/1) - 52 = k
  rw [Nat.div_one,hlog]
  omega

theorem subnormal_excess (u : Nat) (hu : u < 2^52) :
    Ieee.excess Ieee.double u 1 = 0 := by
  change Nat.log2 (u/1) - 52 = 0
  rw [Nat.div_one]
  by_cases hz : u = 0
  · subst u
    simp
  · have hl : Nat.log2 u < 52 := (Nat.log2_lt hz).2 hu
    omega

-- Extract the value component, without assuming away exception flags.
-- The two relevant controls are explicit in this lemma.
theorem round_value_no_flush (t : FloatFormat) (c : Mxcsr) (s : Bool)
    (a b code : Nat)
    (hc : Ieee.excess t a b * Ieee.smallestNormal t +
      Ieee.roundDiv c.mode s a (b * 2 ^ Ieee.excess t a b) = code)
    (ho : Nat.ble (Ieee.infinityCode t) code = false)
    (hm : c.masked.get .underflow = true) (hf : c.flushToZero = false) :
    (Ieee.round t c s a b).value = Ieee.pack t s code := by
  unfold Ieee.round
  dsimp only
  rw [hc]
  have hn : ¬ Ieee.infinityCode t ≤ code := by
    intro hl
    have ht : Nat.ble (Ieee.infinityCode t) code = true :=
      Nat.ble_eq_true_of_le hl
    have hb : false = true := ho.symm.trans ht
    cases hb
  simp [hn,hm,hf]

theorem normal_round_value (s : Bool) (e f : Nat)
    (he : 0 < e) (hmax : e < 2047) (hf : f < 2^52) :
    (Ieee.round Ieee.double Mxcsr.initial s (units e f) 1).value =
    Ieee.pack Ieee.double s (e*2^52+f) := by
  apply round_value_no_flush
  · rw [normal_excess e f he hf, Nat.one_mul]
    change (e-1)*2^52 + Ieee.roundDiv .nearest s ((2^52+f)*2^(e-1)) (2^(e-1)) = _
    rw [exact_round_div s (2^52+f) _ (Nat.two_pow_pos _)]
    omega
  · change Nat.ble (2047*2^52) (e*2^52+f) = false
    have hh : e*2^52+f < 2047*2^52 := by omega
    cases hcmp : Nat.ble (2047*2^52) (e*2^52+f) with
    | false => rfl
    | true => exact False.elim ((Nat.not_le.mpr hh) (Nat.le_of_ble_eq_true hcmp))
  · rfl
  · rfl

theorem subnormal_round_value (s : Bool) (u : Nat) (hu : u < 2^52) :
    (Ieee.round Ieee.double Mxcsr.initial s u 1).value =
    Ieee.pack Ieee.double s u := by
  apply round_value_no_flush
  · rw [subnormal_excess u hu]
    change 0*2^52 + Ieee.roundDiv .nearest s u 1 = u
    have hd := exact_round_div s u 1 (by decide)
    rw [Nat.mul_one] at hd
    rw [hd]
    omega
  · change Nat.ble (2047*2^52) u = false
    have hh : u < 2047*2^52 := by omega
    cases hcmp : Nat.ble (2047*2^52) u with
    | false => rfl
    | true => exact False.elim ((Nat.not_le.mpr hh) (Nat.le_of_ble_eq_true hcmp))
  · rfl
  · rfl

def zeroSumSign (s : Bool) (u : Nat) : Bool := s && (u != 0)

theorem zero_exact_sum (s : Bool) (u : Nat) :
    Ieee.add .nearest (.finite false 0) (.finite s u) =
      .ratio (zeroSumSign s u) u 1 := by
  cases s
  · simp [Ieee.add, zeroSumSign]
  · by_cases hu : u = 0
    · subst u
      rfl
    · have hne : (0 == u) = false := by simp [Ne.symm hu]
      simp [Ieee.add, zeroSumSign, hu, hne]

#print axioms exact_round_div
#print axioms normal_excess
#print axioms subnormal_excess
#print axioms round_value_no_flush
#print axioms normal_round_value
#print axioms subnormal_round_value
#print axioms zero_exact_sum
end Formal020503Rattle
