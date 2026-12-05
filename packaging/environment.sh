#!/usr/bin/env bash
SUPEROPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUPEROPT_ROOT
export ALIVE="$SUPEROPT_ROOT/toolchain/alive-tv"
export VERSION=21
export REVISION=913e1556032ee70a9ebf147b5a0c7e10086b7490
export PYTHONPATH="$SUPEROPT_ROOT"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export VIRTUAL_ENV="$SUPEROPT_ROOT/.venv"
unset PYTHONHOME
export PATH="/usr/bin:/bin:$VIRTUAL_ENV/bin"
test -x "$ALIVE" || return 3
test -x "$VIRTUAL_ENV/bin/python" || return 3
"$VIRTUAL_ENV/bin/python" -c 'from runtime.build_info import verify_assets, verify_system_tools; verify_assets(); verify_system_tools()' || return 3
