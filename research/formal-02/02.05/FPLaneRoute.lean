import ExactRoundRoute

namespace Formal020503Rattle
open X86 X86.Insn
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

abbrev D := Ieee.double
abbrev C := Mxcsr.initial

def laneValue (old x : Bits 64) : Bits 64 :=
  (FloatOp.add.apply .double C old 0 x).value

theorem exponent_binding (x : Bits 64) :
    Bits.field x 52 11 = Formal020503Shared.exponent x := by
  change (x.toNat >>> 52) % 2048 = x.toNat / 4503599627370496 % 2048
  rw [Nat.shiftRight_eq_div_pow] <;> rfl

theorem fraction_binding (x : Bits 64) :
    Bits.field x 0 52 = Formal020503Shared.fraction x := by
  change (x.toNat >>> 0) % 4503599627370496 = x.toNat % 4503599627370496
  rw [Nat.shiftRight_eq_div_pow] <;> simp

theorem zero_unpack : Ieee.unpack D C (0 : Bits 64) = .finite false 0 := by
  decide +kernel

set_option maxRecDepth 32768 in
theorem lane_finite_from_unpack (old x : Bits 64) (s : Bool) (u : Nat)
    (h : Ieee.unpack D C x = .finite s u) :
    laneValue old x = (Ieee.round D C (zeroSumSign s u) u 1).value := by
  unfold laneValue
  rw [Formal020501.double_add_lane_route]
  change (Ieee.binary D C (Ieee.add .nearest) (0#D.width) x).value = _
  have hz : Ieee.unpack D C (0#D.width) = .finite false 0 := zero_unpack
  have hp0 : Ieee.isNan (Ieee.unpack D C (0#D.width)) = false :=
    congrArg Ieee.isNan hz
  have hpx : Ieee.isNan (Ieee.unpack D C x) = false :=
    congrArg Ieee.isNan h
  have hfind : List.find? (fun y : Bits D.width => Ieee.isNan (Ieee.unpack D C y))
      [0#D.width,x] = none := by
    simp [List.find?, hp0, hpx]
  have hadd :
      Ieee.add .nearest (Ieee.unpack D C (0#D.width)) (Ieee.unpack D C x) =
        .ratio (zeroSumSign s u) u 1 := by
    rw [hz,h] <;> exact zero_exact_sum s u
  unfold Ieee.binary Ieee.operate
  dsimp only
  rw [hfind] <;> simp only [List.map,hadd,Ieee.finish]

theorem lane_infinity_from_unpack (old x : Bits 64) (s : Bool)
    (h : Ieee.unpack D C x = .infinity s) :
    laneValue old x = Ieee.pack D s (Ieee.infinityCode D) := by
  unfold laneValue
  rw [Formal020501.double_add_lane_route]
  change (Ieee.binary D C (Ieee.add .nearest) (0#D.width) x).value = _
  have hz : Ieee.unpack D C (0#D.width) = .finite false 0 := zero_unpack
  have hp0 : Ieee.isNan (Ieee.unpack D C (0#D.width)) = false :=
    congrArg Ieee.isNan hz
  have hpx : Ieee.isNan (Ieee.unpack D C x) = false :=
    congrArg Ieee.isNan h
  have hfind : List.find? (fun y : Bits D.width => Ieee.isNan (Ieee.unpack D C y))
      [0#D.width,x] = none := by
    simp [List.find?, hp0, hpx]
  unfold Ieee.binary Ieee.operate
  dsimp only
  rw [hfind] <;> simp only [List.map,hz,h,Ieee.add,Ieee.finish]

theorem lane_nan_from_unpack (old x : Bits 64) (s : Bool)
    (h : Ieee.unpack D C x = .nan s) :
    laneValue old x = Ieee.quiet D x := by
  unfold laneValue
  rw [Formal020501.double_add_lane_route]
  change (Ieee.binary D C (Ieee.add .nearest) (0#D.width) x).value = _
  have hz : Ieee.unpack D C (0#D.width) = .finite false 0 := zero_unpack
  have hp0 : Ieee.isNan (Ieee.unpack D C (0#D.width)) = false :=
    congrArg Ieee.isNan hz
  have hpx : Ieee.isNan (Ieee.unpack D C x) = true :=
    congrArg Ieee.isNan h
  have hfind : List.find? (fun y : Bits D.width => Ieee.isNan (Ieee.unpack D C y))
      [0#D.width,x] = some x := by
    simp [List.find?, hp0, hpx]
  unfold Ieee.binary Ieee.operate
  dsimp only
  rw [hfind] <;> rfl

-- Normal, subnormal and both signed zeros, using actual field extraction.
theorem normal_unpack (x : Bits 64) (e f : Nat)
    (he : Bits.field x 52 11 = e) (hf : Bits.field x 0 52 = f)
    (hlo : 0 < e) (hhi : e < 2047) :
    Ieee.unpack D C x = .finite (Bits.msb x) (units e f) := by
  have h0 : e ≠ 0 := Nat.ne_of_gt hlo
  have h1 : e ≠ 2047 := Nat.ne_of_lt hhi
  change (Ieee.unpack Ieee.double Mxcsr.initial x) = _
  simp [Ieee.unpack, Ieee.double, he,hf,h0,h1,Ieee.smallestNormal,units]

theorem subnormal_unpack (x : Bits 64) (f : Nat)
    (he : Bits.field x 52 11 = 0) (hf : Bits.field x 0 52 = f) :
    Ieee.unpack D C x = .finite (Bits.msb x) f := by
  change (Ieee.unpack Ieee.double Mxcsr.initial x) = _
  simp [Ieee.unpack,Ieee.double,he,hf,Mxcsr.initial]

theorem lane_normal_code (old x : Bits 64) (e f : Nat)
    (he : Bits.field x 52 11 = e) (hf : Bits.field x 0 52 = f)
    (hlo : 0 < e) (hhi : e < 2047) (hfr : f < 2^52) :
    laneValue old x = Ieee.pack D (Bits.msb x) (e*2^52+f) := by
  rw [lane_finite_from_unpack old x (Bits.msb x) (units e f)
    (normal_unpack x e f he hf hlo hhi)]
  have hp : 0 < units e f := by
    unfold units
    exact Nat.mul_pos (by omega) (Nat.two_pow_pos _)
  have hsign : zeroSumSign (Bits.msb x) (units e f) = Bits.msb x := by
    simp [zeroSumSign,Nat.ne_of_gt hp]
  rw [hsign]
  exact normal_round_value _ e f hlo hhi hfr

theorem lane_subnormal_code (old x : Bits 64) (f : Nat)
    (he : Bits.field x 52 11 = 0) (hf : Bits.field x 0 52 = f)
    (hfr : f < 2^52) :
    laneValue old x = Ieee.pack D (zeroSumSign (Bits.msb x) f) f := by
  rw [lane_finite_from_unpack old x (Bits.msb x) f (subnormal_unpack x f he hf)]
  exact subnormal_round_value _ f hfr

theorem lane_infinity_code (old x : Bits 64)
    (he : Bits.field x 52 11 = 2047) (hf : Bits.field x 0 52 = 0) :
    laneValue old x = Ieee.pack D (Bits.msb x) (Ieee.infinityCode D) := by
  apply lane_infinity_from_unpack old x (Bits.msb x)
  simp [Ieee.unpack,Ieee.double,he,hf]

theorem lane_nan_code (old x : Bits 64) (f : Nat)
    (he : Bits.field x 52 11 = 2047) (hf : Bits.field x 0 52 = f)
    (hn : f ≠ 0) :
    laneValue old x = Ieee.quiet D x := by
  apply lane_nan_from_unpack old x (!Bits.bit x 51)
  simp [Ieee.unpack,Ieee.double,he,hf,hn]

#print axioms exponent_binding
#print axioms fraction_binding
#print axioms zero_unpack
#print axioms lane_finite_from_unpack
#print axioms lane_infinity_from_unpack
#print axioms lane_nan_from_unpack
#print axioms normal_unpack
#print axioms subnormal_unpack
#print axioms lane_normal_code
#print axioms lane_subnormal_code
#print axioms lane_infinity_code
#print axioms lane_nan_code
end Formal020503Rattle
