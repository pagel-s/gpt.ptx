#!/bin/bash
set -e

if [ "${D24_CPU_PREFLIGHT:-0}" = "1" ]; then
  echo "Running CPU-only D24 optimizer dispatch preflight..."
  bash build/py_retry.sh tools/check_benchmark_schedule.py
  ./.venv/bin/python tools/check_d24_runtime_plan_skeleton.py
  ./.venv/bin/python tools/check_d24_gradient_reduction.py
  ./.venv/bin/python tools/check_d24_adamw_optimizer.py
  if ! ./.venv/bin/python tools/check_d24_optimizer_dispatch.py; then
    echo "D24 CPU-only optimizer dispatch preflight failed."
    echo "The current artifacts are not a valid mixed optimizer boundary."
    echo "When CUDA is available, rerun: bash build/build_test_d24_optimizer_dispatch.sh"
    exit 1
  fi
  echo "D24 CPU-only optimizer dispatch preflight passed."
  exit 0
fi

echo "Generating shared D24 runtime gradients..."
./build/build_test_d24_runtime_plan_skeleton.sh
./build/build_test_d24_gradient_reduction.sh

echo "Running D24 Muon optimizer dispatch gate..."
D24_REUSE_D24_GRADIENTS=1 ./build/build_test_d24_muon_gate_optimizer.sh

echo "Running D24 AdamW optimizer dispatch gate..."
D24_REUSE_D24_RUNTIME=1 ./build/build_test_d24_adamw_optimizer.sh

echo "Checking mixed D24 optimizer dispatch coverage..."
./.venv/bin/python tools/check_d24_optimizer_dispatch.py

echo "D24 mixed optimizer dispatch test passed."
