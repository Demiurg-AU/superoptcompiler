import FloatRoute
import SharedRead

namespace Formal020502Rattle
open X86 Formal020502Shared
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def digitsNat (bs : List Formal020502Shared.Byte) : Nat :=
  List.foldr (fun b v => b.toNat + 256*v) 0 bs

theorem digits_cons (b : Formal020502Shared.Byte) (bs : List Formal020502Shared.Byte) :
    digitsNat (b::bs) = b.toNat + 256 * digitsNat bs := rfl

theorem digits_append (xs ys : List Formal020502Shared.Byte) :
    digitsNat (xs++ys) = digitsNat xs + 256^xs.length * digitsNat ys := by
  induction xs with
  | nil => simp [digitsNat]
  | cons x xs ih =>
    simp only [List.cons_append, digits_cons, ih, List.length_cons,
      Nat.pow_succ, Nat.mul_add]
    ac_rfl

theorem digits_bound (xs : List Formal020502Shared.Byte) :
    digitsNat xs < 256^xs.length := by
  induction xs with
  | nil => decide
  | cons x xs ih =>
    rw [digits_cons, List.length_cons, Nat.pow_succ]
    have hx : x.toNat < 256 := x.isLt
    omega

theorem append_toNat {m n : Nat} (hi : BitVec m) (lo : BitVec n) :
    (hi ++ lo).toNat = hi.toNat * 2^n + lo.toNat := by
  rw [BitVec.toNat_append, ← Nat.shiftLeft_add_eq_or_of_lt lo.isLt, Nat.shiftLeft_eq]

theorem word_digits (mem : Nat → Formal020502Shared.Byte) (addr : Nat) :
    (wordAt mem addr).toNat = digitsNat (block8 mem addr) := by
  simp only [wordAt, packLE8, append_toNat, block8, digitsNat,
    List.foldr_cons, List.foldr_nil] <;> omega

theorem block8_length (mem : Nat → Formal020502Shared.Byte) (addr : Nat) :
    (block8 mem addr).length = 8 := rfl

theorem bytes32_length (mem : Nat → Formal020502Shared.Byte) (base off : Nat) :
    (bytes32 mem base off).length = 32 := by
  simp [bytes32, block8_length]

theorem quad_toNat (mem : Nat → Formal020502Shared.Byte) (base off : Nat) :
    (packQuad (quadAt mem base off)).toNat = digitsNat (bytes32 mem base off) := by
  simp only [packQuad, quadAt, append_toNat, word_digits, bytes32,
    digits_append, block8_length, List.length_append] <;> omega

-- Conditional on agreement of the *resolved input bytes*, not on equality
-- of the computed words. No virtual-memory translation claim is made.
theorem read_value (t : Contents) (loc : Loc)
    (mem : Nat → Formal020502Shared.Byte) (base off : Nat)
    (h : loc.map t.get = bytes32 mem base off) :
    Contents.read t 256 loc = packQuad (quadAt mem base off) := by
  apply BitVec.eq_of_toNat_eq
  rw [Contents.read, h]
  change digitsNat (bytes32 mem base off) % 2^256 = _
  rw [quad_toNat]
  have hb := digits_bound (bytes32 mem base off)
  rw [bytes32_length] at hb
  exact Nat.mod_eq_of_lt hb

theorem packQuad_lanes (q : Quad) :
    (Bits.lane (packQuad q) 64 0, Bits.lane (packQuad q) 64 1,
      Bits.lane (packQuad q) 64 2, Bits.lane (packQuad q) 64 3) = q := by
  rcases q with ⟨a,b,c,d⟩
  change (BitVec.extractLsb' 0 64 ((d++c)++(b++a)),
    BitVec.extractLsb' 64 64 ((d++c)++(b++a)),
    BitVec.extractLsb' 128 64 ((d++c)++(b++a)),
    BitVec.extractLsb' 192 64 ((d++c)++(b++a))) = (a,b,c,d)
  have h0 : BitVec.extractLsb' 0 64 ((d++c)++(b++a)) = a := by
    calc
      _ = BitVec.extractLsb' 0 64 (b++a) := BitVec.extractLsb'_append_eq_of_add_le (by decide)
      _ = a := BitVec.extractLsb'_append_eq_right
  have h1 : BitVec.extractLsb' 64 64 ((d++c)++(b++a)) = b := by
    calc
      _ = BitVec.extractLsb' 64 64 (b++a) := BitVec.extractLsb'_append_eq_of_add_le (by decide)
      _ = b := BitVec.extractLsb'_append_eq_left
  have h2 : BitVec.extractLsb' 128 64 ((d++c)++(b++a)) = c := by
    calc
      _ = BitVec.extractLsb' 0 64 (d++c) := BitVec.extractLsb'_append_eq_of_le (by decide)
      _ = c := BitVec.extractLsb'_append_eq_right
  have h3 : BitVec.extractLsb' 192 64 ((d++c)++(b++a)) = d := by
    calc
      _ = BitVec.extractLsb' 64 64 (d++c) := BitVec.extractLsb'_append_eq_of_le (by decide)
      _ = d := BitVec.extractLsb'_append_eq_left
  rw [h0,h1,h2,h3]

theorem read_quad_relation (t : Contents) (loc : Loc)
    (mem : Nat → Formal020502Shared.Byte) (base off : Nat)
    (h : loc.map t.get = bytes32 mem base off) :
    let v := Contents.read t 256 loc
    (Bits.lane v 64 0, Bits.lane v 64 1, Bits.lane v 64 2, Bits.lane v 64 3) =
       quadAt mem base off := by
  dsimp only
  rw [read_value t loc mem base off h]
  exact packQuad_lanes (quadAt mem base off)

#print axioms digits_cons
#print axioms digits_append
#print axioms digits_bound
#print axioms append_toNat
#print axioms word_digits
#print axioms block8_length
#print axioms bytes32_length
#print axioms quad_toNat
#print axioms read_value
#print axioms packQuad_lanes
#print axioms read_quad_relation
end Formal020502Rattle
