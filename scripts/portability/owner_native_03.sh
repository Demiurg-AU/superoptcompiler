#!/usr/bin/env bash
# OWNER-NATIVE-03 on the owner machine (Tiger Lake, WSL2). Usage:
#   bash scripts/portability/owner_native_03.sh <SHA> [<windows-downloads-dir>]
# Runs in a NEW worktree at exactly <SHA>; stops if HEAD differs. Nothing is merged, main is untouched,
# the run writes a new directory and never overwrites one. Exit code = owner_native_check exit code
# (verdict), or 90+ for a procedure error before the check ran.
set -u
SHA="${1:?usage: owner_native_03.sh <SHA> [downloads-dir]}"
DL="${2:-/mnt/c/Users/${USER_WIN:-Admin}/Downloads}"
REPO="${SUPEROPT_REPO:-$HOME/workspace/superoptcompiler}"
WT="$HOME/workspace/superopt-native-03-$(date -u +%Y%m%dT%H%M%SZ)"
cd "$REPO" || exit 91
git fetch origin integration/cloud-completion || exit 92
git worktree add "$WT" "$SHA" || exit 93
cd "$WT" || exit 94
test "$(git rev-parse HEAD)" = "$(git rev-parse "$SHA^{commit}")" || { echo "HEAD_MISMATCH"; exit 95; }
echo HEAD_OK
VENV="$WT/.venv-native-03"
python3 -m venv --system-site-packages "$VENV" || exit 96
"$VENV/bin/python" -c "import numpy, z3, pytest" || "$VENV/bin/pip" install -q numpy z3-solver pytest || exit 97
# Step 3: characterizations of THIS machine (machine-conditional proofs: silu/swiglu/softmax, composite block).
# They are written under runtime/numeric_characterization/data as new untracked files; tracked files are not changed.
"$VENV/bin/python" -m runtime.numeric_characterization.run expf || exit 98
for K in silu swiglu; do for P in avx512_generic avx2_generic scalar_c; do
  "$VENV/bin/python" -m runtime.numeric_characterization.run "$K" "$P" || exit 98
done; done
"$VENV/bin/python" -m runtime.numeric_characterization.run_wide || exit 99
"$VENV/bin/python" scripts/portability/owner_native_check.py \
  --env-label "NATIVE owner Tiger Lake, WSL2" --out-name OWNER-NATIVE-03
RC=$?
RUN=$(ls -d evidence/portability/OWNER-NATIVE-03/RUN-* 2>/dev/null | tail -1)
echo "OWNER_CHECK_EXIT=$RC"
if [ -n "$RUN" ]; then
  echo "REPORT=$RUN/owner-check.json"
  (cd "$RUN" && sha256sum -c --quiet SHA256SUMS && echo RUN_SUMS_OK)
  tar -C evidence/portability/OWNER-NATIVE-03 -czf "$DL/OWNER-NATIVE-03.tgz" "$(basename "$RUN")" \
    -C "$WT/runtime/numeric_characterization" data && sha256sum "$DL/OWNER-NATIVE-03.tgz"
fi
exit $RC
