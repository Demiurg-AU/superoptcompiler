#!/usr/bin/env bash
# Offline build from an explicit Git revision and a sealed dependency snapshot.
set -euo pipefail
umask 022
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 SOURCE_COMMIT DEPENDENCY_DIRECTORY WORK_DIRECTORY OUTPUT_ARCHIVE" >&2
    exit 2
fi
ROOT=${SUPEROPT_GIT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
REVISION_SOURCE=$1
DEPS=$(realpath "$2")
WORK=$(realpath -m "$3")
ARCHIVE=$(realpath -m "$4")
test ! -e "$WORK"
test ! -e "$ARCHIVE"
test ! -e "$ARCHIVE.sha256"
mkdir -p "$WORK" "$(dirname "$ARCHIVE")"
STAGE="$WORK/stage"
mkdir "$STAGE"
export ROOT DEPS WORK ARCHIVE STAGE REVISION_SOURCE
export LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CONFIG_FILE=/dev/null
export CARGO_NET_OFFLINE=true
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV ALIVE RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export PATH="/usr/bin:/bin:/usr/local/bin:$HOME/.cargo/bin"
export SOURCE_DATE_EPOCH=$(git -C "$ROOT" show -s --format=%ct "$REVISION_SOURCE")
(cd "$DEPS" && sha256sum -c DEPENDENCIES_SHA256SUMS >/dev/null)
git -C "$ROOT" archive "$REVISION_SOURCE" | tar -xf - -C "$STAGE"
(cd "$STAGE" && sha256sum requirements.lock dependencies.lock.json engine/egraph/Cargo.lock) > "$WORK/source-locks.sha256"
# Verify the sealed dependency snapshot was derived from this project's exact locks.
/usr/bin/python3 - "$STAGE" "$DEPS" <<'PY'
import json, pathlib, hashlib, sys, re
stage, deps = map(pathlib.Path, sys.argv[1:])
lock = json.loads((stage/'dependencies.lock.json').read_text())
assert hashlib.sha256((stage/'requirements.lock').read_bytes()).hexdigest() == lock['python_lock_sha256']
def parse(path, hashed=False):
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'): continue
        m = re.fullmatch(r'([A-Za-z0-9_.-]+)==([^\s]+)' + (r' --hash=sha256:[a-f0-9]{64}' if hashed else ''), line.strip())
        assert m, line
        key = re.sub(r'[-_.]+','-',m[1]).lower()
        assert key not in out
        out[key] = m[2]
    return out
assert parse(stage/'requirements.lock') == parse(deps/'requirements.hashed.lock', True)
PY
printf '=== OFFLINE PYTHON INSTALL ===\n'
/usr/bin/python3 -m venv --symlinks "$STAGE/.venv"
PY="$STAGE/.venv/bin/python"
"$PY" -m pip install --no-index --no-deps --no-compile --only-binary=:all: --require-hashes --find-links "$DEPS/wheels" -r "$DEPS/requirements.hashed.lock"
"$PY" -m pip check
printf '=== ALIVE2 FROM PINNED SOURCE ===\n'
ALIVE_REV=913e1556032ee70a9ebf147b5a0c7e10086b7490
ALIVE_LOCAL="$ROOT/third_party/alive2-v21"
test "$(git -C "$ALIVE_LOCAL" rev-parse HEAD)" = "$ALIVE_REV"
test -z "$(git -C "$ALIVE_LOCAL" status --porcelain)"
git clone --local --no-hardlinks --no-checkout "$ALIVE_LOCAL" "$WORK/alive-src"
git -C "$WORK/alive-src" checkout --detach "$ALIVE_REV"
test "$(git -C "$WORK/alive-src" rev-parse HEAD)" = "$ALIVE_REV"
test -z "$(git -C "$WORK/alive-src" status --porcelain)"
test "$(git -C "$WORK/alive-src" describe --tags --dirty --always)" = v21.0
git -C "$WORK/alive-src" archive --format=tar "$ALIVE_REV" > "$WORK/alive-source-check.tar"
cmp "$WORK/alive-source-check.tar" "$DEPS/sources/alive2-v21-$ALIVE_REV.tar"
rm "$WORK/alive-source-check.tar"
echo 'ALIVE2_PINNED_GIT_SOURCE: PASS'
cmake -S "$WORK/alive-src" -B "$WORK/alive-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/clang-21 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
    -DLLVM_DIR=/usr/lib/llvm-21/lib/cmake/llvm -DCMAKE_PREFIX_PATH=/usr/lib/llvm-21 \
    -DCMAKE_C_FLAGS="-ffile-prefix-map=$WORK=/superopt-build" \
    -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$WORK=/superopt-build" \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DBUILD_TV=ON
cmake --build "$WORK/alive-build" --target alive-tv --parallel 3
mkdir "$STAGE/toolchain"
install -m 755 "$WORK/alive-build/alive-tv" "$STAGE/toolchain/alive-tv"
printf '=== E-GRAPH FROM LOCKED RUST SOURCE ===\n'
mkdir "$WORK/cargo-home"
# Rewrite only the absolute vendor directory from the validated snapshot.
"$PY" - "$DEPS" "$WORK/cargo-home/config.toml" <<'PY'
import json, sys, pathlib
from pathlib import Path
D, cfg = map(Path, sys.argv[1:])
meta = json.loads((D/'build-dependencies.json').read_text())
v = D / Path(meta['rust_vendor']).name
assert v.is_dir() and v.resolve().is_relative_to(D.resolve())
cfg.write_text('[source.crates-io]\nreplace-with = "vendored-sources"\n[source.vendored-sources]\ndirectory = '+json.dumps(str(v))+'\n[net]\noffline = true\n')
PY
# rustup proxies need the existing RUSTUP_HOME, but Cargo's registry/config is isolated.
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
CARGO_HOME="$WORK/cargo-home" CARGO_TARGET_DIR="$WORK/rust-target" \
RUSTFLAGS="--remap-path-prefix=$WORK=/superopt-build --remap-path-prefix=$DEPS=/superopt-dependencies" \
"$HOME/.cargo/bin/cargo" build --manifest-path "$STAGE/engine/egraph/Cargo.toml" --release --locked --offline
mkdir -p "$STAGE/engine/egraph/target/release"
install -m 755 "$WORK/rust-target/release/superopt-egraph" "$STAGE/engine/egraph/target/release/superopt-egraph"
printf '=== REGENERATE BASELINE AND PROVENANCE ===\n'
export ALIVE="$STAGE/toolchain/alive-tv" PYTHONPATH="$STAGE" VIRTUAL_ENV="$STAGE/.venv"
export PATH="/usr/bin:/bin:$STAGE/.venv/bin:/usr/local/bin:$HOME/.cargo/bin"
(cd "$STAGE" && "$PY" scripts/build_assets_v0183.py)
printf '=== FULL SOURCE REGRESSION ===\n'
if [ "${SUPEROPT_SKIP_DUPLICATE_REGRESSION:-0}" = 0 ]; then
    (cd "$STAGE" && "$PY" -m pytest -q tests -o cache_dir="$WORK/pytest-cache") | tee "$WORK/source-regression.log"
else
    echo 'SECOND_BUILD_REGRESSION: NOT_REPEATED' | tee "$WORK/source-regression.log"
fi
printf '=== NORMALIZE AND SEAL DISTRIBUTION ===\n'
(cd "$STAGE" && "$PY" scripts/seal_package_v0183.py)
# GNU tar format matches the strict installer. Hardlink expansion prevents
# archive hardlinks; symlinks are validated, not dereferenced.
tar --format=gnu --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner --hard-dereference -C "$STAGE" -cf - . | gzip -n > "$ARCHIVE.partial"
mv -T --no-clobber "$ARCHIVE.partial" "$ARCHIVE"
test ! -e "$ARCHIVE.partial"
(cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "BUILD_ARCHIVE: $ARCHIVE"
