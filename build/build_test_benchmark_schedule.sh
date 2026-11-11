#!/usr/bin/env bash
# Independently validate native plans and float assets in temporary directories.
set -euo pipefail
cd "$(dirname "$0")/.."
origin=$PWD
python=${PYTHON:-$origin/.venv/bin/python}
[[ $python == /* ]] || python=$origin/$python
[[ -x $python ]] || { echo 'plan checks need Python with NumPy' >&2; exit 2; }
"$python" -m unittest discover -s tests -p test_native_schedule.py -v
echo 'NATIVE MODEL PREPARATION VERIFIED: parameterized assembly plans and float assets match the independent reference.'
