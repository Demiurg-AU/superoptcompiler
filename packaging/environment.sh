#!/usr/bin/env bash

SUPEROPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export SUPEROPT_ROOT

export ALIVE="$SUPEROPT_ROOT/toolchain/alive-tv"

export VERSION=21

export REVISION=913e1556032ee70a9ebf147b5a0c7e10086b7490

export PYTHONPATH="$SUPEROPT_ROOT"

export PYTHONNOUSERSITE=1

export VIRTUAL_ENV="$SUPEROPT_ROOT/.venv"

unset PYTHONHOME

export PATH="$VIRTUAL_ENV/bin:/usr/bin:/bin"

test -x "$ALIVE" || return 1

test -x "$VIRTUAL_ENV/bin/python" || return 1

"$VIRTUAL_ENV/bin/python" -c '
import hashlib
import pathlib
import sys

path = pathlib.Path(sys.argv[1])

expected = (
    "e4f8a54d62a2ef4fb0c6136a66e06bcb7ef"
    "0e37b2377d39e2f934cc4fdf8bd83"
)

actual = hashlib.sha256(path.read_bytes()).hexdigest()

if actual != expected:
    raise SystemExit("ALIVE2_INTEGRITY_FAILURE")
' "$ALIVE" || return 1
