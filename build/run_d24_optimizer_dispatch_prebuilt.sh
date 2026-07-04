#!/bin/bash
set -e

required_binaries=(
  build/test_d24_runtime_plan_skeleton
  build/test_d24_gradient_reduction
  build/test_d24_muon_gate_optimizer
  build/test_d24_adamw_optimizer
)

warn_if_mount_cache() {
  local cache_path="$1"
  if [ -n "${cache_path}" ] && [[ "${cache_path}" == /mnt/* ]]; then
    echo "Warning: D24 cache is under ${cache_path}; /mnt-backed storage can make the 88GB reducer I/O-bound. Prefer native Linux storage such as /tmp/minimalgpt_artifacts for local full gates."
  fi
}

for binary in "${required_binaries[@]}"; do
  if [ ! -x "${binary}" ]; then
    echo "Missing prebuilt D24 binary: ${binary}"
    exit 1
  fi
done

warn_if_mount_cache "${D24_ARTIFACT_CACHE:-}"
warn_if_mount_cache "${D24_OUTPUT_CACHE:-}"

if [ "${D24_CPU_PREFLIGHT:-0}" = "1" ]; then
  echo "Running CPU-only D24 optimizer dispatch preflight..."
  ./.venv/bin/python tools/offload_d24_outputs.py \
    --require-targets \
    --asm tests/test_d24_runtime_plan_skeleton.asm \
    --name d24_frontier_backward_contribution_sources_f32.bin \
    --name d24_frontier_reduced_parameter_grads_f32.bin \
    --name d24_muon_gate_param_gpu_f32.bin \
    --name d24_muon_gate_momentum_gpu_f32.bin \
    --name d24_muon_gate_second_gpu_f32.bin \
    --name d24_muon_gate_update_gpu_f32.bin \
    --name d24_muon_large_param_gpu_f32.bin \
    --name d24_muon_large_momentum_gpu_f32.bin \
    --name d24_muon_large_second_gpu_f32.bin \
    --name d24_muon_large_update_gpu_f32.bin \
    --name d24_muon_gate_optimizer_checkpoint_f32.bin \
    --name d24_adamw_param_gpu_f32.bin \
    --name d24_adamw_first_gpu_f32.bin \
    --name d24_adamw_second_gpu_f32.bin \
    --name d24_adamw_summary_i64.bin \
    --name d24_adamw_parameter_source_f32.bin \
    --name d24_adamw_reduced_parameter_grads_f32.bin \
    --name d24_adamw_optimizer_checkpoint_f32.bin
  bash build/py_retry.sh tools/check_benchmark_schedule.py
  ./.venv/bin/python tools/check_d24_runtime_plan_skeleton.py
  ./.venv/bin/python tools/check_d24_gradient_reduction.py
  ./.venv/bin/python tools/check_d24_adamw_optimizer.py
  ./.venv/bin/python tools/check_d24_optimizer_dispatch.py
  echo "D24 CPU-only optimizer dispatch preflight passed."
  exit 0
fi

echo "Generating benchmark schedule manifests..."
bash build/py_retry.sh tools/gen_benchmark_schedule.py

echo "Checking benchmark schedule manifests..."
bash build/py_retry.sh tools/check_benchmark_schedule.py

echo "Running prebuilt D24 runtime plan skeleton..."
./.venv/bin/python tools/offload_d24_outputs.py \
  --clean \
  --asm tests/test_d24_runtime_plan_skeleton.asm
./build/test_d24_runtime_plan_skeleton

echo "Checking D24 runtime plan skeleton output..."
./.venv/bin/python tools/check_d24_runtime_plan_skeleton.py

echo "Preparing D24 contribution source image..."
if [ -n "${D24_ARTIFACT_CACHE:-}" ]; then
  echo "Using D24 artifact cache: ${D24_ARTIFACT_CACHE}"
fi
./.venv/bin/python tools/prepare_d24_gradient_contribution_sources.py

echo "Running prebuilt D24 4x8 gradient reduction test..."
./.venv/bin/python tools/offload_d24_outputs.py \
  --clean \
  --name d24_frontier_reduced_parameter_grads_f32.bin
./build/test_d24_gradient_reduction

echo "Checking D24 reduced gradient image..."
./.venv/bin/python tools/check_d24_gradient_reduction.py

echo "Running prebuilt D24 Muon optimizer dispatch gate..."
./.venv/bin/python tools/offload_d24_outputs.py \
  --clean \
  --name d24_muon_gate_param_gpu_f32.bin \
  --name d24_muon_gate_momentum_gpu_f32.bin \
  --name d24_muon_gate_second_gpu_f32.bin \
  --name d24_muon_gate_update_gpu_f32.bin \
  --name d24_muon_large_param_gpu_f32.bin \
  --name d24_muon_large_momentum_gpu_f32.bin \
  --name d24_muon_large_second_gpu_f32.bin \
  --name d24_muon_large_update_gpu_f32.bin \
  --name d24_muon_gate_optimizer_checkpoint_f32.bin
./build/test_d24_muon_gate_optimizer

echo "Checking D24 Muon gate optimizer outputs..."
./.venv/bin/python tools/check_d24_muon_gate_optimizer.py

echo "Checking full-size D24 Muon output against CUDA reference..."
./.venv/bin/python tools/check_d24_muon_large_optimizer.py

echo "Checking all D24 Muon matrix rows and wide/tall CUDA references..."
./.venv/bin/python tools/check_d24_muon_all_optimizer.py

echo "Running prebuilt D24 AdamW optimizer dispatch gate..."
rm -f tests/benchmark_schedule/d24_adamw_step_i64.bin
./.venv/bin/python tools/offload_d24_outputs.py \
  --clean \
  --name d24_adamw_param_gpu_f32.bin \
  --name d24_adamw_first_gpu_f32.bin \
  --name d24_adamw_second_gpu_f32.bin \
  --name d24_adamw_summary_i64.bin \
  --name d24_adamw_parameter_source_f32.bin \
  --name d24_adamw_reduced_parameter_grads_f32.bin \
  --name d24_adamw_optimizer_checkpoint_f32.bin
./build/test_d24_adamw_optimizer

echo "Checking D24 bounded AdamW optimizer outputs..."
./.venv/bin/python tools/check_d24_adamw_optimizer.py

echo "Checking mixed D24 optimizer dispatch coverage..."
./.venv/bin/python tools/check_d24_optimizer_dispatch.py

echo "D24 prebuilt mixed optimizer dispatch test passed."
