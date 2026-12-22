import MemoryContract
import SharedRead

namespace Formal020502Local
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

theorem quad_model_binding (mem : Formal0104.Bytes) (base off : Nat) :
    Formal0104.quadAt mem base off =
      Formal020502Shared.quadAt mem base off := by
  rfl

theorem local_valid_read (a : Formal0104.Allocation) (p : Formal0104.Pointer)
    (h : Formal0104.sourcePre a p) :
    Formal0104.execRead4 a p 48 =
      some (Formal020502Shared.quadAt a.bytes p.addr 48, a) := by
  rw [Formal0104.corrected_read a p h, quad_model_binding]

#print axioms quad_model_binding
#print axioms local_valid_read
end Formal020502Local
