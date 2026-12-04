#!/usr/bin/env bash

SUPEROPT_ROOT="$(cd \
    "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export SUPEROPT_ROOT

export ALIVE="$SUPEROPT_ROOT/build/alive2-clean-I5fg53U1/alive-tv"

export VERSION=21

export REVISION="913e1556032ee70a9ebf147b5a0c7e10086b7490"

export PYTHONPATH="$SUPEROPT_ROOT"

if [ ! -x "$SUPEROPT_ROOT/.venv/bin/python" ]; then
    echo "HOLD_PYTHON_ENVIRONMENT_MISSING" >&2
    return 3
fi

if [ ! -x "$ALIVE" ]; then
    echo "HOLD_ALIVE2_MISSING" >&2
    return 3
fi

printf '%s  %s\n' \
    "e4f8a54d62a2ef4fb0c6136a66e06bcb7ef0e37b2377d39e2f934cc4fdf8bd83" \
    "$ALIVE" | sha256sum -c - >/dev/null || return 3

source "$SUPEROPT_ROOT/.venv/bin/activate"
