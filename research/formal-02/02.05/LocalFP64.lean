import FPContract
import LocalRead
import SharedFP64

namespace Formal020503Local
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

theorem raw_contract_binding (x : BitVec 64) :
    Formal0105.plusPosZero x = Formal020503Shared.plusPosZero x := by
  rfl

theorem quad_contract_binding (q : Formal020502Shared.Quad) :
    Formal0105.addQuad q = Formal020503Shared.addQuad q := by
  rfl

theorem local_fp_admitted (mx : BitVec 32) (q : Formal020502Shared.Quad)
    (h : Formal0105.mxOK mx) :
    Formal0105.evalAdd4 mx q = some (Formal020503Shared.addQuad q) := by
  rw [Formal0105.env_admitted mx q h, quad_contract_binding]

#print axioms raw_contract_binding
#print axioms quad_contract_binding
#print axioms local_fp_admitted
end Formal020503Local
