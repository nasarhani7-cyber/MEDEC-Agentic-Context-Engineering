#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${ACE_PY:?Set ACE_PY in config/paths.env}"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$ACE_PY" "$@"
