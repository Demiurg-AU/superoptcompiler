/-
  SuperOptCompiler — Formal Semantics & Lowering Soundness in Lean 4.36.0
  Proves by structural induction over arbitrary ASTs `HighExpr`:
    1. `fuseOps_sound`: multi-pattern operator fusion
         - `silu (matmul a b)          -> fused_matmul_silu a b`
         - `matmul (rmsnorm x g) w     -> fused_rmsnorm_matmul x g w`
       preserves exact denotational semantics for all environments.
    2. `lower_correct`: compiling `fuseOps e` to stack-machine instructions `LowProg`
       and executing `execLow` produces `some [evalHigh ops env e]`.
-/

namespace SuperOpt

inductive HighExpr where
  | var (id : Nat) : HighExpr
  | matmul (a b : HighExpr) : HighExpr
  | silu (x : HighExpr) : HighExpr
  | rmsnorm (x g : HighExpr) : HighExpr
  | add (a b : HighExpr) : HighExpr
  | fused_matmul_silu (a b : HighExpr) : HighExpr
  | fused_rmsnorm_matmul (x g w : HighExpr) : HighExpr
  deriving Repr, DecidableEq

structure TensorOps where
  opMatmul : Int → Int → Int
  opSilu : Int → Int
  opRmsnorm : Int → Int → Int
  opAdd : Int → Int → Int

def evalHigh (ops : TensorOps) (env : Nat → Int) : HighExpr → Int
  | .var id => env id
  | .matmul a b => ops.opMatmul (evalHigh ops env a) (evalHigh ops env b)
  | .silu x => ops.opSilu (evalHigh ops env x)
  | .rmsnorm x g => ops.opRmsnorm (evalHigh ops env x) (evalHigh ops env g)
  | .add a b => ops.opAdd (evalHigh ops env a) (evalHigh ops env b)
  | .fused_matmul_silu a b => ops.opSilu (ops.opMatmul (evalHigh ops env a) (evalHigh ops env b))
  | .fused_rmsnorm_matmul x g w =>
      ops.opMatmul (ops.opRmsnorm (evalHigh ops env x) (evalHigh ops env g)) (evalHigh ops env w)

def fuseOps : HighExpr → HighExpr
  | .var id => .var id
  | .rmsnorm x g => .rmsnorm (fuseOps x) (fuseOps g)
  | .add a b => .add (fuseOps a) (fuseOps b)
  | .fused_matmul_silu a b => .fused_matmul_silu (fuseOps a) (fuseOps b)
  | .fused_rmsnorm_matmul x g w => .fused_rmsnorm_matmul (fuseOps x) (fuseOps g) (fuseOps w)
  | .matmul a b =>
      let fa := fuseOps a
      let fb := fuseOps b
      match fa with
      | .rmsnorm x g => .fused_rmsnorm_matmul x g fb
      | _ => .matmul fa fb
  | .silu x =>
      match fuseOps x with
      | .matmul a b => .fused_matmul_silu a b
      | other => .silu other

theorem fuseOps_sound (ops : TensorOps) (env : Nat → Int) (e : HighExpr) :
    evalHigh ops env (fuseOps e) = evalHigh ops env e := by
  induction e with
  | var id => rfl
  | rmsnorm x g ihx ihg => simp [fuseOps, evalHigh, ihx, ihg]
  | add a b iha ihb => simp [fuseOps, evalHigh, iha, ihb]
  | fused_matmul_silu a b iha ihb => simp [fuseOps, evalHigh, iha, ihb]
  | fused_rmsnorm_matmul x g w ihx ihg ihw => simp [fuseOps, evalHigh, ihx, ihg, ihw]
  | matmul a b iha ihb =>
      simp only [fuseOps]
      have hsub : ops.opMatmul (evalHigh ops env (fuseOps a)) (evalHigh ops env (fuseOps b)) =
                  ops.opMatmul (evalHigh ops env a) (evalHigh ops env b) := by
        rw [iha, ihb]
      cases h : fuseOps a with
      | rmsnorm x g => rw [h] at hsub; simpa [evalHigh] using hsub
      | var id => rw [h] at hsub; simpa [evalHigh] using hsub
      | matmul a1 b1 => rw [h] at hsub; simpa [evalHigh] using hsub
      | silu y => rw [h] at hsub; simpa [evalHigh] using hsub
      | add a1 b1 => rw [h] at hsub; simpa [evalHigh] using hsub
      | fused_matmul_silu a1 b1 => rw [h] at hsub; simpa [evalHigh] using hsub
      | fused_rmsnorm_matmul x g w => rw [h] at hsub; simpa [evalHigh] using hsub
  | silu x ihx =>
      simp only [fuseOps]
      cases h : fuseOps x with
      | matmul a b =>
          have h1 : evalHigh ops env (HighExpr.matmul a b) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | var id =>
          have h1 : evalHigh ops env (HighExpr.var id) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | silu y =>
          have h1 : evalHigh ops env (HighExpr.silu y) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | rmsnorm y g =>
          have h1 : evalHigh ops env (HighExpr.rmsnorm y g) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | add a b =>
          have h1 : evalHigh ops env (HighExpr.add a b) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | fused_matmul_silu a b =>
          have h1 : evalHigh ops env (HighExpr.fused_matmul_silu a b) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | fused_rmsnorm_matmul y g w =>
          have h1 : evalHigh ops env (HighExpr.fused_rmsnorm_matmul y g w) = evalHigh ops env x := by rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1

inductive LowInst where
  | pushVar (id : Nat) : LowInst
  | lMatmul : LowInst
  | lSilu : LowInst
  | lRmsnorm : LowInst
  | lAdd : LowInst
  | lFusedMatmulSilu : LowInst
  | lFusedRmsnormMatmul : LowInst
  deriving Repr, DecidableEq

abbrev LowProg := List LowInst

def lowerExpr : HighExpr → LowProg
  | .var id => [.pushVar id]
  | .matmul a b => lowerExpr a ++ lowerExpr b ++ [.lMatmul]
  | .silu x => lowerExpr x ++ [.lSilu]
  | .rmsnorm x g => lowerExpr x ++ lowerExpr g ++ [.lRmsnorm]
  | .add a b => lowerExpr a ++ lowerExpr b ++ [.lAdd]
  | .fused_matmul_silu a b => lowerExpr a ++ lowerExpr b ++ [.lFusedMatmulSilu]
  | .fused_rmsnorm_matmul x g w => lowerExpr x ++ lowerExpr g ++ lowerExpr w ++ [.lFusedRmsnormMatmul]

def execLow (ops : TensorOps) (env : Nat → Int) : LowProg → List Int → Option (List Int)
  | [], stk => some stk
  | .pushVar id :: rest, stk => execLow ops env rest (env id :: stk)
  | .lMatmul :: rest, vb :: va :: stk => execLow ops env rest (ops.opMatmul va vb :: stk)
  | .lSilu :: rest, vx :: stk => execLow ops env rest (ops.opSilu vx :: stk)
  | .lRmsnorm :: rest, vg :: vx :: stk => execLow ops env rest (ops.opRmsnorm vx vg :: stk)
  | .lAdd :: rest, vb :: va :: stk => execLow ops env rest (ops.opAdd va vb :: stk)
  | .lFusedMatmulSilu :: rest, vb :: va :: stk => execLow ops env rest (ops.opSilu (ops.opMatmul va vb) :: stk)
  | .lFusedRmsnormMatmul :: rest, vw :: vg :: vx :: stk =>
      execLow ops env rest (ops.opMatmul (ops.opRmsnorm vx vg) vw :: stk)
  | _, _ => none

theorem execLow_append (ops : TensorOps) (env : Nat → Int) (p1 p2 : LowProg) (stk : List Int) :
    execLow ops env (p1 ++ p2) stk =
      match execLow ops env p1 stk with
      | some stk' => execLow ops env p2 stk'
      | none => none := by
  induction p1 generalizing stk with
  | nil => rfl
  | cons inst rest ih =>
      cases inst with
      | pushVar id => simpa [execLow] using ih (env id :: stk)
      | lMatmul =>
          cases stk with
          | nil => rfl

          | cons vb s1 => cases s1 with | nil => rfl | cons va s2 => simpa [execLow] using ih (ops.opMatmul va vb :: s2)
      | lSilu =>
          cases stk with
          | nil => rfl
          | cons vx s1 => simpa [execLow] using ih (ops.opSilu vx :: s1)
      | lRmsnorm =>
          cases stk with
          | nil => rfl

          | cons vg s1 => cases s1 with | nil => rfl | cons vx s2 => simpa [execLow] using ih (ops.opRmsnorm vx vg :: s2)
      | lAdd =>
          cases stk with
          | nil => rfl

          | cons vb s1 => cases s1 with | nil => rfl | cons va s2 => simpa [execLow] using ih (ops.opAdd va vb :: s2)
      | lFusedMatmulSilu =>
          cases stk with
          | nil => rfl

          | cons vb s1 => cases s1 with | nil => rfl | cons va s2 => simpa [execLow] using ih (ops.opSilu (ops.opMatmul va vb) :: s2)
      | lFusedRmsnormMatmul =>
          cases stk with
          | nil => rfl
          | cons vw s1 =>
              cases s1 with
              | nil => rfl
              | cons vg s2 =>
                  cases s2 with
                  | nil => rfl
                  | cons vx s3 => simpa [execLow] using ih (ops.opMatmul (ops.opRmsnorm vx vg) vw :: s3)

theorem lowerExpr_correct (ops : TensorOps) (env : Nat → Int) (e : HighExpr) (stk : List Int) :
    execLow ops env (lowerExpr e) stk = some (evalHigh ops env e :: stk) := by
  induction e generalizing stk with
  | var id => rfl
  | matmul a b iha ihb => simp [lowerExpr, execLow_append, iha, ihb, execLow, evalHigh]
  | silu x ihx => simp [lowerExpr, execLow_append, ihx, execLow, evalHigh]
  | rmsnorm x g ihx ihg => simp [lowerExpr, execLow_append, ihx, ihg, execLow, evalHigh]
  | add a b iha ihb => simp [lowerExpr, execLow_append, iha, ihb, execLow, evalHigh]
  | fused_matmul_silu a b iha ihb => simp [lowerExpr, execLow_append, iha, ihb, execLow, evalHigh]
  | fused_rmsnorm_matmul x g w ihx ihg ihw => simp [lowerExpr, execLow_append, ihx, ihg, ihw, execLow, evalHigh]

theorem lower_correct (ops : TensorOps) (env : Nat → Int) (e : HighExpr) :
    execLow ops env (lowerExpr (fuseOps e)) [] = some [evalHigh ops env e] := by
  rw [lowerExpr_correct, fuseOps_sound]

end SuperOpt
