import SharedRead

namespace Formal020503Shared
open Formal020502Shared

-- The raw-word observation contract, independent of either model.
abbrev Word := BitVec 64

def exponent (x : Word) : Nat := x.toNat / 4503599627370496 % 2048
def fraction (x : Word) : Nat := x.toNat % 4503599627370496
def rawNaN (x : Word) : Bool := (exponent x == 2047) && (fraction x != 0)
def rawQuiet (x : Word) : Word :=
  BitVec.ofNat 64 ((if x.toNat / 9223372036854775808 = 0 then 0
                   else 9223372036854775808) +
    9218868437227405312 + (2251799813685248 + x.toNat % 2251799813685248))
def plusPosZero (x : Word) : Word :=
  if rawNaN x then rawQuiet x
  else if x = (0x8000000000000000 : Word) then 0 else x
def addQuad (q : Quad) : Quad :=
  (plusPosZero q.1, plusPosZero q.2.1, plusPosZero q.2.2.1, plusPosZero q.2.2.2)

end Formal020503Shared
