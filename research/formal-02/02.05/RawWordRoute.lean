import FPLaneRoute

namespace Formal020504
open X86 Formal020503Shared
open Formal020503Rattle
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

-- Generalize the already verified zero-splice argument to a one-bit write.
theorem set_bit_projection (x : Bits 64) (lo i : Nat) (b : Bool)
    (hi : i < 64) :
    (Bits.setBit x lo b).getLsbD i =
      (if i = lo then b else x.getLsbD i) := by
  have hb (j : Nat) : (Bits.ofBool 1 b).getLsbD j =
      (decide (j = 0) && b) := by
    cases b <;> simp [Bits.ofBool, BitVec.getLsbD_one]
  simp only [Bits.setBit, Bits.splice, Bits.slice, Bits.zext,
    BitVec.getLsbD_xor, BitVec.getLsbD_setWidth,
    BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft, hb]
  by_cases h : i < lo
  · have hn : i ≠ lo := by omega
    simp [hi,h,hn]
  · have hl : lo ≤ i := by omega
    have hd : i-lo < 64 := by omega
    have ha : lo+(i-lo) = i := by omega
    by_cases he : i = lo
    · subst i
      cases hx : x.getLsbD lo <;> cases b <;>
        simp [hi,hx] <;> simpa only [BitVec.getLsbD_eq_getElem hi] using hx
    · have hm : ¬ i-lo < 1 := by omega
      have hz : i-lo ≠ 0 := by omega
      simp [hi,h,hl,hd,ha,hm,hz,he]

def signWord (s : Bool) : BitVec 1 := if s then 1 else 0

theorem pack_append (s : Bool) (code : Nat) :
    Ieee.pack D s code = signWord s ++ BitVec.ofNat 63 code := by
  change Bits.setBit (BitVec.ofNat 64 code) 63 s = _
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  rw [set_bit_projection _ _ _ _ hi, BitVec.getLsbD_append]
  by_cases h : i < 63
  · have hn : i ≠ 63 := by omega
    simp only [if_neg hn, BitVec.getLsbD_ofNat,
      hi, h, decide_true, Bool.true_and, ite_true]
  · have he : i = 63 := by omega
    subst i
    cases s <;> simp [signWord,BitVec.getLsbD_one]

theorem pack_nat (s : Bool) (code : Nat) (hc : code < 9223372036854775808) :
    (Ieee.pack D s code).toNat =
      (if s then 9223372036854775808 else 0) + code := by
  change BitVec.toNat (Ieee.pack D s code) = _
  rw [pack_append, Formal020502Rattle.append_toNat]
  change (signWord s).toNat * 9223372036854775808 +
    code % 9223372036854775808 = _
  rw [Nat.mod_eq_of_lt hc]
  cases s <;> simp [signWord]

theorem sign_binding (x : Bits 64) :
    Bits.msb x = decide (9223372036854775808 ≤ x.toNat) := by
  exact BitVec.getLsbD_last x

theorem exponent_bound (x : Word) : exponent x < 2048 :=
  Nat.mod_lt _ (by decide)

theorem fraction_bound (x : Word) : fraction x < 4503599627370496 :=
  Nat.mod_lt _ (by decide)

theorem pack_reconstruct (x : Word) :
    Ieee.pack D (Bits.msb x) (exponent x * 4503599627370496 + fraction x) = x := by
  have he := exponent_bound x
  have hf := fraction_bound x
  have hb : exponent x * 4503599627370496 + fraction x < 9223372036854775808 := by
    omega
  apply BitVec.eq_of_toNat_eq
  rw [pack_nat _ _ hb,sign_binding]
  have hx : x.toNat < 18446744073709551616 := x.isLt
  simp only [exponent, fraction] at he hf hb ⊢
  by_cases hs : 9223372036854775808 ≤ x.toNat
  · simp only [hs, decide_true, ite_true]
    omega
  · simp only [hs, decide_false, Bool.false_eq_true, ite_false]
    omega

theorem quiet_append (x : Word) :
    Ieee.quiet D x = (BitVec.extractLsb' 52 12 x ++ (1#1)) ++
      BitVec.extractLsb' 0 51 x := by
  change Bits.setBit x 51 true = _
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  rw [set_bit_projection _ _ _ _ hi]
  simp only [BitVec.getLsbD_append, BitVec.getLsbD_extractLsb',
    BitVec.getLsbD_one]
  by_cases h : i < 51
  · have hn : i ≠ 51 := by omega
    simp [h,hn]
  · by_cases he : i = 51
    · subst i
      simp
    · have h1 : ¬ i-51 < 1 := by omega
      have h12 : i-51-1 < 12 := by omega
      have ha : 52+(i-51-1) = i := by omega
      simp [h,he,h1,h12,ha]

theorem quiet_raw (x : Word) (he : exponent x = 2047) :
    Ieee.quiet D x = rawQuiet x := by
  apply BitVec.eq_of_toNat_eq
  rw [quiet_append, Formal020502Rattle.append_toNat, Formal020502Rattle.append_toNat]
  change ((x.toNat >>> 52) % 4096 * 2 + 1) * 2251799813685248 +
      (x.toNat >>> 0) % 2251799813685248 =
    ((if x.toNat / 9223372036854775808 = 0 then 0 else 9223372036854775808) +
      9218868437227405312 + (2251799813685248 + x.toNat % 2251799813685248)) %
      18446744073709551616
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
  change (x.toNat / 4503599627370496 % 4096 * 2 + 1) * 2251799813685248 +
      x.toNat % 2251799813685248 = _
  have hx : x.toNat < 18446744073709551616 := x.isLt
  unfold exponent at he
  by_cases hs : x.toNat / 9223372036854775808 = 0
  · simp only [hs,ite_true]
    omega
  · simp only [hs,ite_false]
    omega

#print axioms set_bit_projection
#print axioms pack_append
#print axioms pack_nat
#print axioms sign_binding
#print axioms exponent_bound
#print axioms fraction_bound
#print axioms pack_reconstruct
#print axioms quiet_append
#print axioms quiet_raw
end Formal020504
