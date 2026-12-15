#!/usr/bin/env bash
# OWNER-NATIVE-04 on the owner machine (Tiger Lake, WSL2). Usage:
#   bash scripts/portability/owner_native_04.sh <SHA> [<windows-downloads-dir>]
# OWNER-NATIVE-01/02/03 and their scripts, lists and evidence are unchanged; this is a separate run.
# NEW worktree at exactly <SHA>; stops if HEAD differs. Nothing is merged, main is untouched; the run writes a new
# directory and never overwrites one. Exit code = owner_native_check exit code (verdict) or 90+ for a procedure
# error before the check ran.
set -u
SHA="${1:?usage: owner_native_04.sh <SHA> [downloads-dir]}"
DL="${2:-/mnt/c/Users/${USER_WIN:-Admin}/Downloads}"
REPO="${SUPEROPT_REPO:-$HOME/workspace/superoptcompiler}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
WT="$HOME/workspace/superopt-native-04-$STAMP"
cd "$REPO" || exit 91
git fetch origin integration/cloud-completion-v3 || exit 92
git worktree add "$WT" "$SHA" || exit 93
cd "$WT" || exit 94
test "$(git rev-parse HEAD)" = "$(git rev-parse "$SHA^{commit}")" || { echo "HEAD_MISMATCH"; exit 95; }
echo HEAD_OK
VENV="$WT/.venv-native-04"
python3 -m venv --system-site-packages "$VENV" || exit 96
"$VENV/bin/python" -c "import numpy, z3, pytest, mpmath, cvc5, ml_dtypes" || \
  "$VENV/bin/pip" install -q numpy z3-solver pytest mpmath cvc5 ml_dtypes==0.7.0 || exit 97
PRE="$WT/evidence/portability/OWNER-NATIVE-04/PRE-$STAMP"
mkdir -p "$PRE"
# Step A (C-24-A): the distribution manifest of THIS machine, measured with the repository generator. It is used
# explicitly through SUPEROPT_DISTRIBUTION_MANIFEST (recorded in every report); its tools are compared with the
# 2.4.0 pins so that continuity with the 2.4.0 distribution is visible, not assumed.
"$VENV/bin/python" scripts/portability/make_distribution_manifest.py 2.5.0 "$PRE/DISTRIBUTION-2.5.0.owner.json" || exit 98
"$VENV/bin/python" - "$PRE" <<'PY' || exit 98
import json, sys
from pathlib import Path
pre = Path(sys.argv[1])
own = json.loads((pre / "DISTRIBUTION-2.5.0.owner.json").read_text())
old = json.loads(Path("DISTRIBUTION.json").read_text())
cmp = {k: ("SAME" if (old.get("system_tools", {}).get(k) or {}).get("sha256") == v.get("sha256") else
           "DIFFERENT" if v.get("sha256") else "ABSENT_HERE") for k, v in own["system_tools"].items()}
(pre / "tools-vs-2.4.0.json").write_text(json.dumps(cmp, indent=1))
print(json.dumps(cmp))
PY
export SUPEROPT_DISTRIBUTION_MANIFEST="$PRE/DISTRIBUTION-2.5.0.owner.json"
# Step A2 (C-25/C-26 prerequisites; their tests FAIL, never skip, without them):
#  - external proof checker ethos at the commit cvc5 1.5.0 pins, built from source outside the worktree
#    (needs git, cmake, ninja, a C++ compiler; GMP headers are extracted from the libgmp-dev .deb, not installed)
#  - llvm-mc-22 / llvm-objdump-22: the owner's LLVM 22 if installed, else EXTRACTED from apt.llvm.org packages
#    (not installed, not put on PATH)
ETHOS="${SUPEROPT_ETHOS_DIR:-$HOME/.cache/superopt-ethos}"
sh scripts/portability/build_ethos.sh "$ETHOS" > "$PRE/ethos-build.txt" 2>&1 || { echo "ETHOS_BUILD_FAILED (see $PRE/ethos-build.txt)"; }
export SUPEROPT_ETHOS_DIR="$ETHOS"
if command -v llvm-mc-22 >/dev/null && command -v llvm-objdump-22 >/dev/null; then
  export C26_LLVM22_BIN="$(dirname "$(command -v llvm-mc-22)")"
else
  X="$HOME/.cache/superopt-llvm22x"; mkdir -p "$X" "$X/bin"
  (cd "$X" && apt-get download llvm-22 libllvm22 >/dev/null 2>&1 && for f in *.deb; do dpkg -x "$f" root; done) \
    || echo "LLVM22_EXTRACT_FAILED (apt.llvm.org source list needed)"
  L="$X/root/usr/lib"
  for t in llvm-mc llvm-objdump; do
    printf '#!/bin/sh\nLD_LIBRARY_PATH=%s/llvm-22/lib:%s/x86_64-linux-gnu exec %s/llvm-22/bin/%s "$@"\n' "$L" "$L" "$L" "$t" > "$X/bin/$t-22"
    chmod +x "$X/bin/$t-22"
  done
  export C26_LLVM22_BIN="$X/bin"
fi
echo "{\"ethos_dir\": \"$SUPEROPT_ETHOS_DIR\", \"c26_llvm22_bin\": \"$C26_LLVM22_BIN\"}" > "$PRE/prerequisites.json"
# Step B (C-23/C-21/C-29): characterizations of THIS machine, resumable, reproduced (receipts), coverage-checked,
# archived. Re-running the script resumes: present files and valid receipts are skipped.
"$VENV/bin/python" scripts/portability/on04_characterize.py "$PRE" || exit 99
# Step C: the check against the frozen OWNER-NATIVE-04 list
"$VENV/bin/python" scripts/portability/owner_native_check.py \
  --env-label "NATIVE owner Tiger Lake, WSL2" --out-name OWNER-NATIVE-04 \
  --frozen evidence/portability/CLOUD3/ACCEPT/expected-new-test-ids.v4.json
RC=$?
RUN=$(ls -d evidence/portability/OWNER-NATIVE-04/RUN-* 2>/dev/null | tail -1)
echo "OWNER_CHECK_EXIT=$RC"
if [ -n "$RUN" ]; then
  echo "REPORT=$RUN/owner-check.json"
  (cd "$RUN" && sha256sum -c --quiet SHA256SUMS && echo RUN_SUMS_OK)
  tar -C evidence/portability/OWNER-NATIVE-04 -czf "$DL/OWNER-NATIVE-04.tgz" "$(basename "$RUN")" "$(basename "$PRE")" \
    && sha256sum "$DL/OWNER-NATIVE-04.tgz"
fi
exit $RC
