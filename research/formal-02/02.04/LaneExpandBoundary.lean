import LaneReadBoundary

namespace Formal0204
open X86 X86.Insn
open Formal0203
set_option maxRecDepth 32768
set_option maxHeartbeats 1000000

theorem zero_lanes_expanded :
    writeLanes xorShape 0 (0#128) = mergeZeroWith (writeVec .vex 0) := by
  simp only [writeLanes, xorShape, Shape.whole, inactiveLanes, activeWithin,
    activeAmong, Size.bits, mergeZeroWith]

#print axioms zero_lanes_expanded
end Formal0204
