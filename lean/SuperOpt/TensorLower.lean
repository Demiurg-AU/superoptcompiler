/-
  SuperOptCompiler — Formal Semantics & Lowering Soundness in Lean 4.36.0
  Proves:
    1. `fuseMatmulSilu_sound`: algebraic/fusion rewrite `silu (matmul a b) -> fused_matmul_silu a b`
       preserves denotational semantics for all expressions.
    2. `lower_correct`: lowering a fused high-level tensor expression `HighExpr` to target
       stack-machine instructions `LowInst` and executing `execLow` produces the exact
       denotational value of the original unoptimized expression.
-/

namespace SuperOpt

inductive HighExpr where
  | var (id : Nat) : HighExpr
  | matmul (a b : HighExpr) : HighExpr
  | silu (x : HighExpr) : HighExpr
  | add (a b : HighExpr) : HighExpr
  | fused_matmul_silu (a b : HighExpr) : HighExpr
  deriving Repr, DecidableEq

structure TensorOps where
  opMatmul : Int → Int → Int
  opSilu : Int → Int
  opAdd : Int → Int → Int

def evalHigh (ops : TensorOps) (env : Nat → Int) : HighExpr → Int
  | .var id => env id
  | .matmul a b => ops.opMatmul (evalHigh ops env a) (evalHigh ops env b)
  | .silu x => ops.opSilu (evalHigh ops env x)
  | .add a b => ops.opAdd (evalHigh ops env a) (evalHigh ops env b)
  | .fused_matmul_silu a b => ops.opSilu (ops.opMatmul (evalHigh ops env a) (evalHigh ops env b))

def fuseMatmulSilu : HighExpr → HighExpr
  | .var id => .var id
  | .matmul a b => .matmul (fuseMatmulSilu a) (fuseMatmulSilu b)
  | .add a b => .add (fuseMatmulSilu a) (fuseMatmulSilu b)
  | .fused_matmul_silu a b => .fused_matmul_silu (fuseMatmulSilu a) (fuseMatmulSilu b)
  | .silu x =>
      match fuseMatmulSilu x with
      | .matmul a b => .fused_matmul_silu a b
      | other => .silu other

theorem fuseMatmulSilu_sound (ops : TensorOps) (env : Nat → Int) (e : HighExpr) :
    evalHigh ops env (fuseMatmulSilu e) = evalHigh ops env e := by
  induction e with
  | var id => rfl
  | matmul a b iha ihb => simp [fuseMatmulSilu, evalHigh, iha, ihb]
  | add a b iha ihb => simp [fuseMatmulSilu, evalHigh, iha, ihb]
  | fused_matmul_silu a b iha ihb => simp [fuseMatmulSilu, evalHigh, iha, ihb]
  | silu x ihx =>
      simp only [fuseMatmulSilu]
      cases h : fuseMatmulSilu x with
      | matmul a b =>
          have h1 : evalHigh ops env (HighExpr.matmul a b) = evalHigh ops env x := by
            rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | var id =>
          have h1 : evalHigh ops env (HighExpr.var id) = evalHigh ops env x := by
            rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | silu y =>
          have h1 : evalHigh ops env (HighExpr.silu y) = evalHigh ops env x := by
            rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | add a b =>
          have h1 : evalHigh ops env (HighExpr.add a b) = evalHigh ops env x := by
            rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1
      | fused_matmul_silu a b =>
          have h1 : evalHigh ops env (HighExpr.fused_matmul_silu a b) = evalHigh ops env x := by
            rw [← h]; exact ihx
          simpa [evalHigh] using congrArg ops.opSilu h1

inductive LowInst where
  | pushVar (id : Nat) : LowInst
  | lMatmul : LowInst
  | lSilu : LowInst
  | lAdd : LowInst
  | lFusedMatmulSilu : LowInst
  deriving Repr, DecidableEq

abbrev LowProg := List LowInst

def lowerExpr : HighExpr → LowProg
  | .var id => [.pushVar id]
  | .matmul a b => lowerExpr a ++ lowerExpr b ++ [.lMatmul]
  | .silu x => lowerExpr x ++ [.lSilu]
  | .add a b => lowerExpr a ++ lowerExpr b ++ [.lAdd]
  | .fused_matmul_silu a b => lowerExpr a ++ lowerExpr b ++ [.lFusedMatmulSilu]

def execLow (ops : TensorOps) (env : Nat → Int) : LowProg → List Int → Option (List Int)
  | [], stk => some stk
  | .pushVar id :: rest, stk => execLow ops env rest (env id :: stk)
  | .lMatmul :: rest, vb :: va :: stk => execLow ops env rest (ops.opMatmul va vb :: stk)
  | .lSilu :: rest, vx :: stk => execLow ops env rest (ops.opSilu vx :: stk)
  | .lAdd :: rest, vb :: va :: stk => execLow ops env rest (ops.opAdd va vb :: stk)
  | .lFusedMatmulSilu :: rest, vb :: va :: stk => execLow ops env rest (ops.opSilu (ops.opMatmul va vb) :: stk)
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
          | cons vb s1 =>
              cases s1 with
              | nil => rfl
              | cons va s2 => simpa [execLow] using ih (ops.opMatmul va vb :: s2)
      | lSilu =>
          cases stk with
          | nil => rfl
          | cons vx s1 => simpa [execLow] using ih (ops.opSilu vx :: s1)
      | lAdd =>
          cases stk with
          | nil => rfl
          | cons vb s1 =>
              cases s1 with
              | nil => rfl
              | cons va s2 => simpa [execLow] using ih (ops.opAdd va vb :: s2)
      | lFusedMatmulSilu =>
          cases stk with
          | nil => rfl
          | cons vb s1 =>
              cases s1 with
              | nil => rfl
              | cons va s2 => simpa [execLow] using ih (ops.opSilu (ops.opMatmul va vb) :: s2)

theorem lowerExpr_correct (ops : TensorOps) (env : Nat → Int) (e : HighExpr) (stk : List Int) :
    execLow ops env (lowerExpr e) stk = some (evalHigh ops env e :: stk) := by
  induction e generalizing stk with
  | var id => rfl
  | matmul a b iha ihb =>
      simp [lowerExpr, execLow_append, iha, ihb, execLow, evalHigh]
  | silu x ihx =>
      simp [lowerExpr, execLow_append, ihx, execLow, evalHigh]
  | add a b iha ihb =>
      simp [lowerExpr, execLow_append, iha, ihb, execLow, evalHigh]
  | fused_matmul_silu a b iha ihb =>
      simp [lowerExpr, execLow_append, iha, ihb, execLow, evalHigh]

theorem lower_correct (ops : TensorOps) (env : Nat → Int) (e : HighExpr) :
    execLow ops env (lowerExpr (fuseMatmulSilu e)) [] = some [evalHigh ops env e] := by
  rw [lowerExpr_correct, fuseMatmulSilu_sound]

end SuperOpt
