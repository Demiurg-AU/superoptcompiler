#!/bin/sh
# C-26: per-instruction isel predicates of the X86 backend of LLVM 22.1.8, from LLVM's own TableGen records.
# Sparse checkout of llvm-project at tag llvmorg-22.1.8 (llvm/include + llvm/lib/Target/X86), then
# llvm-tblgen-22 -print-records X86.td, streamed (the -dump-json backend needs more memory than this host has).
# Output: OUT.tsv  "<record>\t  list<Predicate> Predicates = [...];"  for every record that has a Predicates field.
# Usage: scripts/portability/x86_predicates_tblgen.sh SRC_DIR OUT.tsv
set -eu
S=${1:?src dir}; O=${2:?out}
if [ ! -d "$S/llvm" ]; then
  git clone -q --depth 1 --branch llvmorg-22.1.8 --filter=blob:none --sparse https://github.com/llvm/llvm-project "$S"
  git -C "$S" sparse-checkout set llvm/include llvm/lib/Target/X86
fi
test "$(git -C "$S" rev-parse HEAD)" = ca7933e47d3a3451d81e72ac174dcb5aa28b59d1
cd "$S/llvm/lib/Target/X86"
${LLVM_TBLGEN:-llvm-tblgen-22} -print-records -I . -I ../../../include X86.td | awk '
/^def [A-Za-z0-9_]+ \{/ {name=$2; next}
/^  list<Predicate> Predicates = / && name!="" {pred[name]=$0}
/^}/ {if (name in pred) print name "\t" pred[name]; name=""}
' > "$O"
wc -l "$O"
