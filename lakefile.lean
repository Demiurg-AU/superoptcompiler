import Lake
open Lake DSL

package «superopt» where

@[default_target]
lean_lib «SuperOpt» where
  srcDir := "lean"
