import RawWordRoute

namespace Formal020504
open X86 Formal020503Shared Formal020503Rattle Formal020502Shared
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

private abbrev negZero : Word := 0x8000000000000000

private theorem negzero_exp : exponent negZero = 0 := by decide +kernel
private theorem negzero_frac : fraction negZero = 0 := by decide +kernel
private theorem pack_positive_zero : Ieee.pack D false 0 = (0 : Word) := by decide +kernel
private theorem pack_negative_zero : Ieee.pack D true 0 = negZero := by decide +kernel
private theorem pos_zero_value : plusPosZero (0 : Word) = 0 := by decide +kernel
private theorem neg_zero_value : plusPosZero negZero = 0 := by decide +kernel

theorem raw_non_nan (x : Word)
    (h : exponent x ≠ 2047 ∨ fraction x = 0) : rawNaN x = false := by
  rcases h with he | hf
  · simp [rawNaN,he]
  · simp [rawNaN,hf]

theorem raw_nan (x : Word) (he : exponent x = 2047)
    (hf : fraction x ≠ 0) : rawNaN x = true := by
  simp [rawNaN,he,hf]

private theorem raw_nonzero_exponent (x : Word) (he : exponent x ≠ 0) :
    x ≠ negZero := by
  intro h
  exact he ((congrArg exponent h).trans negzero_exp)

private theorem raw_nonzero_fraction (x : Word) (hf : fraction x ≠ 0) :
    x ≠ negZero := by
  intro h
  exact hf ((congrArg fraction h).trans negzero_frac)

private theorem raw_identity (x : Word) (hn : rawNaN x = false) (hz : x ≠ negZero) :
    plusPosZero x = x := by
  simp [plusPosZero,hn,hz]

theorem lane_raw_zero (old x : Word) (he : exponent x = 0) (hf : fraction x = 0) :
    laneValue old x = plusPosZero x := by
  have he' : Bits.field x 52 11 = 0 := (exponent_binding x).trans he
  rw [lane_subnormal_code old x (fraction x) he' (fraction_binding x) (fraction_bound x)]
  have hs : zeroSumSign (Bits.msb x) (fraction x) = false := by
    simp [zeroSumSign,hf]
  rw [hs,hf,pack_positive_zero]
  have hpack := pack_reconstruct x
  simp only [he,hf,Nat.zero_mul,Nat.zero_add] at hpack
  cases hsign : Bits.msb x with
  | false =>
    simp only [hsign,pack_positive_zero] at hpack
    exact ((congrArg plusPosZero hpack.symm).trans pos_zero_value).symm
  | true =>
    simp only [hsign,pack_negative_zero] at hpack
    exact ((congrArg plusPosZero hpack.symm).trans neg_zero_value).symm

theorem lane_raw_subnormal (old x : Word) (he : exponent x = 0)
    (hf : fraction x ≠ 0) : laneValue old x = plusPosZero x := by
  have he' : Bits.field x 52 11 = 0 := (exponent_binding x).trans he
  rw [lane_subnormal_code old x (fraction x) he' (fraction_binding x) (fraction_bound x)]
  have hs : zeroSumSign (Bits.msb x) (fraction x) = Bits.msb x := by
    simp [zeroSumSign,hf]
  rw [hs]
  have hpack := pack_reconstruct x
  simp only [he,Nat.zero_mul,Nat.zero_add] at hpack
  exact hpack.trans (raw_identity x (raw_non_nan x (Or.inl (by omega)))
    (raw_nonzero_fraction x hf)).symm

theorem lane_raw_normal (old x : Word) (he : exponent x ≠ 0)
    (hm : exponent x ≠ 2047) : laneValue old x = plusPosZero x := by
  have hlo : 0 < exponent x := Nat.pos_of_ne_zero he
  have hhi : exponent x < 2047 := by
    have hh := exponent_bound x
    omega
  rw [lane_normal_code old x (exponent x) (fraction x) (exponent_binding x)
    (fraction_binding x) hlo hhi (fraction_bound x)]
  exact (pack_reconstruct x).trans
    (raw_identity x (raw_non_nan x (Or.inl hm)) (raw_nonzero_exponent x he)).symm

theorem lane_raw_infinity (old x : Word) (he : exponent x = 2047)
    (hf : fraction x = 0) : laneValue old x = plusPosZero x := by
  rw [lane_infinity_code old x ((exponent_binding x).trans he) ((fraction_binding x).trans hf)]
  have hpack := pack_reconstruct x
  rw [he,hf] at hpack
  have hh : Ieee.infinityCode D = 2047 * 4503599627370496 + 0 := rfl
  rw [hh]
  exact hpack.trans (raw_identity x (raw_non_nan x (Or.inr hf))
    (raw_nonzero_exponent x (by omega))).symm

theorem lane_raw_nan (old x : Word) (he : exponent x = 2047)
    (hf : fraction x ≠ 0) : laneValue old x = plusPosZero x := by
  rw [lane_nan_code old x (fraction x) ((exponent_binding x).trans he)
    (fraction_binding x) hf]
  rw [quiet_raw x he]
  simp [plusPosZero,raw_nan x he hf]

-- Complete case partition for the single, scoped +0 + x lane operation.
theorem lane_raw_equivalence (old x : Word) :
    laneValue old x = plusPosZero x := by
  by_cases he : exponent x = 0
  · by_cases hf : fraction x = 0
    · exact lane_raw_zero old x he hf
    · exact lane_raw_subnormal old x he hf
  · by_cases hm : exponent x = 2047
    · by_cases hf : fraction x = 0
      · exact lane_raw_infinity old x hm hf
      · exact lane_raw_nan old x hm hf
    · exact lane_raw_normal old x he hm

-- Four jointly selected values, not yet the upstream register transition.
theorem four_lane_raw_equivalence (old q : Quad) :
    (laneValue old.1 q.1, laneValue old.2.1 q.2.1,
     laneValue old.2.2.1 q.2.2.1, laneValue old.2.2.2 q.2.2.2) = addQuad q := by
  simp only [addQuad,lane_raw_equivalence]

#print axioms raw_non_nan
#print axioms raw_nan
#print axioms lane_raw_zero
#print axioms lane_raw_subnormal
#print axioms lane_raw_normal
#print axioms lane_raw_infinity
#print axioms lane_raw_nan
#print axioms lane_raw_equivalence
#print axioms four_lane_raw_equivalence
end Formal020504
