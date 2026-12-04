#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 ARCHIVE INSTALL_DIRECTORY" >&2
    exit 2
fi

archive="$(realpath "$1")"
destination="$(realpath -m "$2")"

test -f "$archive"

manifest="${archive}.sha256"

test -f "$manifest"

if [ -e "$destination" ]; then
    echo "INSTALL_DESTINATION_ALREADY_EXISTS" >&2
    exit 3
fi

echo "=== INSTALL PREFLIGHT ==="

test "$(uname -m)" = "x86_64"

for tool in \
    python3 \
    clang-22 \
    opt-22 \
    llc-22 \
    llvm-mca-22 \
    llvm-objdump-22 \
    mlir-opt-22 \
    mlir-translate-22 \
    z3 \
    tar \
    sha256sum
do
    command -v "$tool" >/dev/null || {
        echo "MISSING_DEPENDENCY: $tool" >&2
        exit 3
    }
done

python3 -c '
import sys
assert sys.version_info[:2] == (3,14), \
    "PYTHON_3_14_REQUIRED"
'

echo "INSTALL_PREFLIGHT: PASS"

echo "=== ARCHIVE INTEGRITY ==="

(
    cd "$(dirname "$archive")"

    sha256sum -c "$(basename "$manifest")"
)

parent="$(dirname "$destination")"

mkdir -p "$parent"

temporary="$(mktemp -d "$parent/.superopt-install-XXXXXXXX")"

cleanup()
{
    if [ -d "$temporary" ]; then
        rm -rf -- "$temporary"
    fi
}

trap cleanup EXIT

echo "=== EXTRACT DISTRIBUTION ==="

tar \
    --no-same-owner \
    --no-same-permissions \
    -xzf "$archive" \
    -C "$temporary"

test -f "$temporary/DISTRIBUTION.json"

test -x "$temporary/superoptc"

test -x "$temporary/.venv/bin/python"

(
    cd "$temporary"

    sha256sum -c PACKAGE_SHA256SUMS >/dev/null
)

echo "PACKAGE_CONTENT_INTEGRITY: PASS"

# Install without overwriting existing files.

test ! -e "$destination"

mv -T --no-clobber "$temporary" "$destination"

test ! -d "$temporary"

echo "=== INSTALLED CLI ==="

(
    cd /tmp

    env -u PYTHONPATH \
        -u PYTHONHOME \
        -u VIRTUAL_ENV \
        -u ALIVE \
        PATH=/usr/bin:/bin \
        "$destination/superoptc" --version

    env -u PYTHONPATH \
        -u PYTHONHOME \
        -u VIRTUAL_ENV \
        -u ALIVE \
        PATH=/usr/bin:/bin \
        "$destination/superoptc" status
)

echo "INSTALLATION: PASS"
echo "INSTALLED_AT: $destination"
