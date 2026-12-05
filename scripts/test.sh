#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd \
    "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT"

source scripts/environment.sh

"$VIRTUAL_ENV/bin/python" -m pytest -q tests "$@"
