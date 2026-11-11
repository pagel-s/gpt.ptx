#!/usr/bin/env bash
# Validate both supported model plans without touching prepared model artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
origin=$PWD
python=${PYTHON:-$origin/.venv/bin/python}
[[ $python == /* ]] || python=$origin/$python
[[ -x $python ]] || { echo 'plan checks need Python with NumPy' >&2; exit 2; }
workspace=$(mktemp -d "${TMPDIR:-/tmp}/baremetalchat-plan-check.XXXXXX")
trap 'rm -rf "$workspace"' EXIT
cd "$workspace"
for profile in native_byte_small native_byte_medium; do
  BENCHMARK_PREFIX=$profile NATIVE_EMBEDDINGS=1 "$python" "$origin/tools/gen_benchmark_schedule.py"
  BENCHMARK_PREFIX=$profile NATIVE_EMBEDDINGS=1 "$python" "$origin/tools/check_benchmark_schedule.py"
done
echo 'NATIVE MODEL PLANS VERIFIED: both sizes, independent structural checks.'
