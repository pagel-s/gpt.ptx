#!/bin/bash
set -e

echo "Preparing D24 mixed source-kind gradient reduction pilot..."
./.venv/bin/python tools/prepare_d24_gradient_reduction_pilot.py

echo "Building D24 mixed source-kind gradient reduction pilot..."
nasm -Iasm/ \
  -DREDUCTION_PLAN_BIN=\"tests/benchmark_schedule/nanochat_d24_speedrun_gradient_reduction_plan_i64.bin\" \
  -DCONTRIBUTION_PLAN_BIN=\"tests/benchmark_schedule/nanochat_d24_speedrun_gradient_contribution_plan_pilot_i64.bin\" \
  -DGRADIENT_IN_PATH=\"tests/benchmark_schedule/d24_frontier_backward_contribution_sources_pilot_f32.bin\" \
  -DGRADIENT_OUT_PATH=\"tests/benchmark_schedule/d24_frontier_reduced_parameter_grads_pilot_f32.bin\" \
  -f elf64 tests/test_d24_gradient_reduction.asm \
  -o build/test_d24_gradient_reduction_pilot.o
ld build/sys.o build/cuda.o build/test_d24_gradient_reduction_pilot.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_d24_gradient_reduction_pilot

echo "Running D24 mixed source-kind gradient reduction pilot..."
./build/test_d24_gradient_reduction_pilot

echo "Checking D24 mixed source-kind gradient reduction pilot..."
./.venv/bin/python tools/check_d24_gradient_reduction_pilot.py

echo "D24 mixed source-kind gradient reduction pilot passed."
