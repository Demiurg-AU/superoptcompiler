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
# PORT-02c: the checks and exit code 3 are unchanged; each failure now names its cause.
test -x "$ALIVE" || { echo "superoptc: ENV_CHECK_FAILED:ALIVE_TV_MISSING: $ALIVE is not an executable file (toolchain not provisioned)" >&2; return 3; }
test -x "$VIRTUAL_ENV/bin/python" || { echo "superoptc: ENV_CHECK_FAILED:VENV_MISSING: $VIRTUAL_ENV/bin/python is not executable (virtualenv not created)" >&2; return 3; }
"$VIRTUAL_ENV/bin/python" -c 'from runtime.build_info import verify_assets, verify_system_tools; verify_assets(); verify_system_tools()' || { echo "superoptc: ENV_CHECK_FAILED:PROVENANCE: asset or system-tool identity check failed (see the RuntimeError above, e.g. TOOLCHAIN_DRIFT:...)" >&2; return 3; }
