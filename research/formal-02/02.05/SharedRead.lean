import Std

namespace Formal020502Shared

abbrev Byte := BitVec 8
abbrev Quad := BitVec 64 × BitVec 64 × BitVec 64 × BitVec 64

def packLE8 (b0 b1 b2 b3 b4 b5 b6 b7 : Byte) : BitVec 64 :=
  (((b7 ++ b6) ++ (b5 ++ b4)) ++ ((b3 ++ b2) ++ (b1 ++ b0)))

def wordAt (mem : Nat → Byte) (addr : Nat) : BitVec 64 :=
  packLE8 (mem (addr+0)) (mem (addr+1)) (mem (addr+2)) (mem (addr+3))
    (mem (addr+4)) (mem (addr+5)) (mem (addr+6)) (mem (addr+7))

def quadAt (mem : Nat → Byte) (base off : Nat) : Quad :=
  (wordAt mem (base+off), wordAt mem (base+(off+8)),
   wordAt mem (base+(off+16)), wordAt mem (base+(off+24)))

def packQuad (q : Quad) : BitVec 256 :=
  ((q.2.2.2 ++ q.2.2.1) ++ (q.2.1 ++ q.1))

def block8 (mem : Nat → Byte) (addr : Nat) : List Byte :=
  [mem (addr+0), mem (addr+1), mem (addr+2), mem (addr+3),
   mem (addr+4), mem (addr+5), mem (addr+6), mem (addr+7)]

def bytes32 (mem : Nat → Byte) (base off : Nat) : List Byte :=
  block8 mem (base+off) ++ block8 mem (base+(off+8)) ++
  block8 mem (base+(off+16)) ++ block8 mem (base+(off+24))

end Formal020502Shared
