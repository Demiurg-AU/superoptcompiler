#!/usr/bin/env bash
# OWNER-NATIVE-04R: restored OWNER-NATIVE-04 run on the owner machine (Tiger Lake, WSL2) after the incident
# remediation (AUD-P3-10 nested witness lock, AUD-P3-11 release components, AUD-P3-05..09 runner robustness).
#   bash scripts/portability/owner_native_04r.sh <SHA> [<windows-downloads-dir>]
#   bash scripts/portability/owner_native_04r.sh --resume <WORKTREE> <RUN_DIR>      (continue an interrupted run)
# OWNER-NATIVE-01..04, their scripts, lists and evidence are unchanged. New worktree at exactly <SHA>; never
# overwrites. Exit code = owner_native_check exit code (verdict) or 90+ for a procedure error before the check.
set -u
URL="${SUPEROPT_GIT_URL:-https://github.com/Demiurg-AU/superoptcompiler}"
BRANCH="${SUPEROPT_BRANCH:-remediation/on04-incidents}"
FROZEN_LIST="evidence/portability/REMED/ACCEPT-v6/expected-new-test-ids.v6.json"
DL="${SUPEROPT_DOWNLOADS:-/mnt/c/Users/${USER_WIN:-Admin}/Downloads}"

report() {   # AUD-P3-08/09: REPORT only for an existing, parseable final JSON; sums are always verified
  local run="$1"
  if [ -n "$run" ] && "$VENV/bin/python" -c 'import json,sys; json.load(open(sys.argv[1]))' "$run/owner-check.json" 2>/dev/null; then
    (cd "$run" && sha256sum -c --quiet SHA256SUMS && echo RUN_SUMS_OK) || echo RUN_SUMS_MISMATCH
    echo "REPORT=$run/owner-check.json"
  else
    echo "REPORT_MISSING_OR_INVALID: ${run:-<no run directory>} (partial report: ${run:-?}/owner-check.partial.json)"
    [ -n "$run" ] && [ -f "$run/SHA256SUMS" ] && (cd "$run" && sha256sum -c --quiet SHA256SUMS && echo RUN_SUMS_OK)
  fi
}

if [ "${1:-}" = "--resume" ]; then
  WT="${2:?--resume <WORKTREE> <RUN_DIR>}"; RUN="${3:?--resume <WORKTREE> <RUN_DIR>}"
  cd "$WT" || exit 94
  VENV="$WT/.venv"
  PRE=$(ls -d evidence/portability/OWNER-NATIVE-04R/PRE-* | tail -1)
  export SUPEROPT_DISTRIBUTION_MANIFEST="$WT/$PRE/DISTRIBUTION-2.5.0.owner.json" ALIVE="$WT/toolchain/alive-tv"
  eval "$("$VENV/bin/python" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("export SUPEROPT_ETHOS_DIR=%s C26_LLVM22_BIN=%s" % (d["ethos_dir"], d["c26_llvm22_bin"]))' "$PRE/prerequisites.json")"
  "$VENV/bin/python" scripts/portability/owner_native_check.py --env-label "NATIVE owner Tiger Lake, WSL2 (04R, resumed)" \
    --out-name OWNER-NATIVE-04R --frozen "$FROZEN_LIST" --resume "$RUN"
  RC=$?; echo "OWNER_CHECK_EXIT=$RC"; report "$RUN"; exit $RC
fi

SHA="${1:?usage: owner_native_04r.sh <SHA> [downloads-dir]}"
[ -n "${2:-}" ] && DL="$2"
REPO="${SUPEROPT_REPO:-$HOME/workspace/superoptcompiler}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
WT="$HOME/workspace/superopt-native-04r-$STAMP"
cd "$REPO" || exit 91
git fetch "$URL" "$BRANCH" || exit 92
git worktree add --detach "$WT" "$SHA" || exit 93
cd "$WT" || exit 94
test "$(git rev-parse HEAD)" = "$(git rev-parse "$SHA^{commit}")" || { echo "HEAD_MISMATCH"; exit 95; }
echo HEAD_OK
VENV="$WT/.venv"                                    # the superoptc launcher expects <root>/.venv
python3 -m venv --system-site-packages "$VENV" || exit 96
"$VENV/bin/python" -c "import numpy, z3, pytest, mpmath, cvc5, ml_dtypes" || \
  "$VENV/bin/pip" install -q numpy z3-solver pytest mpmath cvc5 ml_dtypes==0.7.0 || exit 97
PRE="$WT/evidence/portability/OWNER-NATIVE-04R/PRE-$STAMP"
mkdir -p "$PRE"
# Step A0 (AUD-P3-11): release components BEFORE the manifest is measured: alive-tv (Alive2 v21.0 from the pinned
# source, LLVM 21 at /usr/lib/llvm-21 unless SUPEROPT_LLVM21_PREFIX), egraph (cargo --locked), llvm_baseline kernel +
# dispatch policy (8 native checks). Never overwrites; nothing is skipped: without them the run stops here.
"$VENV/bin/python" scripts/portability/prepare_assets.py "$PRE/assets" \
  ${SUPEROPT_LLVM21_PREFIX:+--llvm21-prefix "$SUPEROPT_LLVM21_PREFIX"} > "$PRE/prepare-assets.txt" 2>&1
PRC=$?
cat "$PRE/prepare-assets.txt" | tail -25
[ $PRC -eq 0 ] || { echo "ASSETS_NOT_READY (see $PRE/assets/asset-preparation.json)"; (cd "$PRE" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS); exit 99; }
export ALIVE="$WT/toolchain/alive-tv"
# Step A (C-24-A): the distribution manifest of THIS machine, measured AFTER Step A0 (records the four digests)
"$VENV/bin/python" scripts/portability/make_distribution_manifest.py 2.5.0 "$PRE/DISTRIBUTION-2.5.0.owner.json" || exit 98
"$VENV/bin/python" - "$PRE" <<'PY' || exit 98
import json, sys
from pathlib import Path
pre = Path(sys.argv[1])
own = json.loads((pre / "DISTRIBUTION-2.5.0.owner.json").read_text())
assert all(v == "PRESENT" for v in own["asset_status"].values()), ("ASSETS_ABSENT_AT_MEASUREMENT", own["asset_status"])
old = json.loads(Path("DISTRIBUTION.json").read_text())
cmp = {k: ("SAME" if (old.get("system_tools", {}).get(k) or {}).get("sha256") == v.get("sha256") else
           "DIFFERENT" if v.get("sha256") else "ABSENT_HERE") for k, v in own["system_tools"].items()}
(pre / "tools-vs-2.4.0.json").write_text(json.dumps(cmp, indent=1))
print(json.dumps({"assets": own["asset_status"], "tools_vs_2.4.0": cmp}))
PY
export SUPEROPT_DISTRIBUTION_MANIFEST="$PRE/DISTRIBUTION-2.5.0.owner.json"
# Step A2 (C-25/C-26 prerequisites; their tests FAIL, never skip, without them)
ETHOS="${SUPEROPT_ETHOS_DIR:-$HOME/.cache/superopt-ethos}"
sh scripts/portability/build_ethos.sh "$ETHOS" > "$PRE/ethos-build.txt" 2>&1 || echo "ETHOS_BUILD_FAILED (see $PRE/ethos-build.txt)"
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
# Step B: characterizations of THIS machine (resumable, receipts, coverage, archive)
"$VENV/bin/python" scripts/portability/on04_characterize.py "$PRE" || exit 99
# Step C: the check against the frozen 04R list; per-test watchdog (SUPEROPT_TEST_TIMEOUT, default 900 s),
# segments, incidents, checkpoints; an interrupted run is continued with --resume <WORKTREE> <RUN_DIR>
"$VENV/bin/python" scripts/portability/owner_native_check.py \
  --env-label "NATIVE owner Tiger Lake, WSL2 (04R)" --out-name OWNER-NATIVE-04R --frozen "$FROZEN_LIST"
RC=$?
RUN=$(ls -d evidence/portability/OWNER-NATIVE-04R/RUN-* 2>/dev/null | tail -1)
echo "OWNER_CHECK_EXIT=$RC"
report "$RUN"
if [ -n "$RUN" ]; then
  tar -C evidence/portability/OWNER-NATIVE-04R -czf "$DL/OWNER-NATIVE-04R.tgz" "$(basename "$RUN")" "$(basename "$PRE")" \
    --exclude='*/alive2-src' --exclude='*/alive2-build' --exclude='*/cargo-target' --exclude='*/dispatch-build' \
    && sha256sum "$DL/OWNER-NATIVE-04R.tgz"
fi
exit $RC
