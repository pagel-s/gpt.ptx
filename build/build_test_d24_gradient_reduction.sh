#!/bin/bash
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
D24_SKIP_REFERENCE_CHECKS="${D24_SKIP_REFERENCE_CHECKS:-0}"

eval "$(
  ./.venv/bin/python - "${BENCHMARK_PREFIX}" <<'PY'
from pathlib import Path
import sys

import numpy as np

prefix = sys.argv[1]
root = Path("tests/benchmark_schedule")
plan = root / f"{prefix}_gradient_reduction_plan_i64.bin"
contrib = root / f"{prefix}_gradient_contribution_plan_i64.bin"
if not plan.exists():
    raise SystemExit(f"missing reduction plan: {plan}")
if not contrib.exists():
    raise SystemExit(f"missing contribution plan: {contrib}")
print(f"PLAN_ROWS={np.fromfile(plan, dtype=np.int64).size // 11}")
print(f"CONTRIBUTIONS={np.fromfile(contrib, dtype=np.int64).size // 8}")
rows = np.fromfile(plan, dtype=np.int64).reshape(-1, 11)
grad_accum = set(int(x) for x in rows[:, 7])
world_size = set(int(x) for x in rows[:, 8])
if len(grad_accum) != 1:
    raise SystemExit(f"mixed grad_accum values in {plan}: {sorted(grad_accum)}")
if len(world_size) != 1:
    raise SystemExit(f"mixed world_size values in {plan}: {sorted(world_size)}")
print(f"GRAD_ACCUM={grad_accum.pop()}")
print(f"WORLD_SIZE={world_size.pop()}")
PY
)"

echo "Building ${BENCHMARK_PREFIX} gradient reduction test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 \
  -DPLAN_ROWS="${PLAN_ROWS}" \
  -DCONTRIBUTIONS="${CONTRIBUTIONS}" \
  -DGRAD_ACCUM="${GRAD_ACCUM}" \
  -DWORLD_SIZE="${WORLD_SIZE}" \
  "-DREDUCTION_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_gradient_reduction_plan_i64.bin\"" \
  "-DCONTRIBUTION_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_gradient_contribution_plan_i64.bin\"" \
  tests/test_d24_gradient_reduction.asm -o build/test_d24_gradient_reduction.o
ld build/sys.o build/cuda.o build/test_d24_gradient_reduction.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_d24_gradient_reduction

echo "Preparing ${BENCHMARK_PREFIX} contribution source image..."
if [ -n "${D24_ARTIFACT_CACHE:-}" ]; then
  echo "Using D24 artifact cache: ${D24_ARTIFACT_CACHE}"
fi
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/prepare_d24_gradient_contribution_sources.py

echo "Running ${BENCHMARK_PREFIX} gradient reduction test..."
./.venv/bin/python tools/offload_d24_outputs.py \
  --clean \
  --name d24_frontier_reduced_parameter_grads_f32.bin
./build/test_d24_gradient_reduction

if [ "${D24_SKIP_REFERENCE_CHECKS}" = "1" ]; then
  echo "${BENCHMARK_PREFIX} gradient reduction completed without Python reference checks."
else
  echo "Checking ${BENCHMARK_PREFIX} reduced gradient image..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/check_d24_gradient_reduction.py
fi
