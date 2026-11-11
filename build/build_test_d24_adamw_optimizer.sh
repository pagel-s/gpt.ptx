#!/bin/bash
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
D24_SKIP_REFERENCE_CHECKS="${D24_SKIP_REFERENCE_CHECKS:-0}"
D24_ADAMW_CARRY_STATE="${D24_ADAMW_CARRY_STATE:-0}"
D24_ADAMW_STEP="${D24_ADAMW_STEP:-1}"
D24_ADAMW_RESIDENT_STEPS="${D24_ADAMW_RESIDENT_STEPS:-1}"
COMBINED_OPTIMIZER_BUILD="${COMBINED_OPTIMIZER_BUILD:-0}"
FUSE_ADAMW="${FUSE_ADAMW:-0}"
RESIDENT_DEFINES=()
COMBINED_DEFINES=()
if [ "${COMBINED_OPTIMIZER_BUILD}" = "1" ]; then
  # produce the AdamW .o only (renamed entry, jmp to muon phase); the combined
  # harness links it with the Muon .o. No standalone link/run here.
  COMBINED_DEFINES+=("-DCOMBINED_OPTIMIZER")
  D24_SKIP_REFERENCE_CHECKS=1
fi
if [ "${FUSE_ADAMW}" = "1" ]; then
  # assemble the reduced gradient into a resident on-device buffer; the resident
  # optimizer reads its grad slices device-to-device (no d24_adamw_reduced disk
  # round-trip). Correctness asserted by the sibling fuse-adamw byte-diff harness.
  COMBINED_DEFINES+=("-DFUSE_ADAMW")
  D24_SKIP_REFERENCE_CHECKS=1
fi
FUSE_ADAMW_CHAIN_BUILD="${FUSE_ADAMW_CHAIN_BUILD:-0}"
if [ "${FUSE_ADAMW_CHAIN_BUILD}" = "1" ]; then
  # produce the AdamW .o only, chained into the fused runtime: adamw_fused_entry
  # reuses the runtime's context+module and jmp's to muon_fused_entry when done.
  # Implies on-device grad (FUSE_ADAMW). The fuse-runtime harness links it.
  COMBINED_DEFINES+=("-DFUSE_ADAMW_CHAIN" "-DFUSE_ADAMW")
  D24_SKIP_REFERENCE_CHECKS=1
  if [ "${FUSE_KLOOP:-0}" = "1" ]; then
    # K-step loop: one resident step per outer iteration on persisted d_state,
    # writeback only on the final step.
    COMBINED_DEFINES+=("-DFUSE_KLOOP" "-DFUSE_KLOOP_STEPS=${FUSE_KLOOP_STEPS:-1}")
    if [ "${FUSE_PROFILE:-0}" = "1" ]; then COMBINED_DEFINES+=("-DFUSE_PROFILE"); fi
    if [ "${FUSE_KLOOP_SKIP_SEED_PUBLISH:-0}" = "1" ]; then COMBINED_DEFINES+=("-DFUSE_KLOOP_SKIP_SEED_PUBLISH"); fi
    if [ "${FUSE_KLOOP_REAL_HEAD:-0}" = "1" ]; then COMBINED_DEFINES+=("-DFUSE_KLOOP_REAL_HEAD"); fi
  fi
fi
if [ "${D24_ADAMW_RESIDENT_STEPS}" -gt 1 ] 2>/dev/null; then
  RESIDENT_DEFINES+=("-DADAMW_RESIDENT_STEPS=${D24_ADAMW_RESIDENT_STEPS}")
  # the resident binary applies N steps internally; the per-step Python checker
  # models a single step, so its correctness is asserted by the sibling
  # resident-vs-sequential byte-diff harness instead.
  D24_SKIP_REFERENCE_CHECKS=1
fi
ADAMW_CHECKPOINT_PATH="tests/benchmark_schedule/d24_adamw_optimizer_checkpoint_f32.bin"
ADAMW_NEXT_CHECKPOINT_PATH="tests/benchmark_schedule/d24_adamw_optimizer_checkpoint_next_f32.bin"
OPTIMIZER_SCHEDULE_BIN_PATH="tests/benchmark_schedule/${BENCHMARK_PREFIX}_optimizer_schedule_f32.bin"
ADAMW_CARRY_DEFINES=()
if [ "${D24_ADAMW_STEP}" -lt 1 ]; then
  echo "D24_ADAMW_STEP must be >= 1; got ${D24_ADAMW_STEP}" >&2
  exit 1
fi
if [ "${D24_ADAMW_CARRY_STATE}" = "1" ]; then
  if [ ! -f "${ADAMW_CHECKPOINT_PATH}" ]; then
    echo "cannot carry AdamW state; missing ${ADAMW_CHECKPOINT_PATH}" >&2
    exit 1
  fi
  ADAMW_CARRY_DEFINES+=("-DADAMW_CARRIED_CHECKPOINT_BIN=\"${ADAMW_CHECKPOINT_PATH}\"")
  ADAMW_CARRY_DEFINES+=("-DADAMW_CHECKPOINT_OUT_BIN=\"${ADAMW_NEXT_CHECKPOINT_PATH}\"")
fi

if [ "${D24_REUSE_D24_RUNTIME:-0}" = "1" ]; then
  echo "Reusing existing benchmark schedule manifests and D24 backward gradients..."
else
  echo "Generating benchmark schedule manifests..."
  bash build/py_retry.sh tools/gen_benchmark_schedule.py

  if [ "${D24_SKIP_REFERENCE_CHECKS}" = "1" ]; then
    echo "Skipping benchmark schedule reference checks."
  else
    echo "Checking benchmark schedule manifests..."
    bash build/py_retry.sh tools/check_benchmark_schedule.py
  fi

  echo "Generating D24 backward scalar gradients..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./build/build_test_d24_runtime_plan_skeleton.sh
fi

eval "$(
  ./.venv/bin/python - "${BENCHMARK_PREFIX}" <<'PY'
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path("tools").resolve()))
from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS

prefix = sys.argv[1]
root = Path("tests/benchmark_schedule")
adamw = root / f"{prefix}_adamw_plan_i64.bin"
chunks = root / f"{prefix}_adamw_chunk_plan_i64.bin"
contrib = root / f"{prefix}_gradient_contribution_plan_i64.bin"
topology = root / f"{prefix}_topology_meta_i64.bin"
reduction = root / f"{prefix}_adamw_gradient_reduction_plan_i64.bin"
layer_forward = root / f"{prefix}_layer_forward_plan_i64.bin"
for path in (adamw, chunks, contrib, topology, reduction, layer_forward):
    if not path.exists():
        raise SystemExit(f"missing AdamW build input: {path}")
adamw_rows = np.fromfile(adamw, dtype=np.int64).reshape(-1, 13)
chunk_rows = np.fromfile(chunks, dtype=np.int64).reshape(-1, 13)
contrib_rows = np.fromfile(contrib, dtype=np.int64).reshape(-1, 8)
topology_meta = np.fromfile(topology, dtype=np.int64)
reduction_rows = np.fromfile(reduction, dtype=np.int64).reshape(-1, 11)
layer_forward_rows = np.fromfile(layer_forward, dtype=np.int64).reshape(
    -1, len(LAYER_FORWARD_PLAN_FIELDS)
)
print(f"ADAMW_ROWS={adamw_rows.shape[0]}")
print(f"ADAMW_CHUNK_ROWS={chunk_rows.shape[0]}")
print(f"SAMPLE_VALUES={int(chunk_rows[:, 6].max())}")
print(f"CONTRIBUTIONS={contrib_rows.shape[0]}")
print(f"D24_MODEL_DIM={int(topology_meta[1])}")
print(f"D24_BOUNDED_TOKEN_ROWS={int(layer_forward_rows[0, LAYER_FORWARD_PLAN_FIELDS.index('token_rows')])}")
print(f"ADAMW_GRAD_ACCUM={int(reduction_rows[0, 7])}")
print(f"ADAMW_WORLD_SIZE={int(reduction_rows[0, 8])}")
PY
)"

# The runtime selects the schedule step from the full schedule table; the
# step number is delivered through the step file, never by slicing data files.
./.venv/bin/python - "${D24_ADAMW_STEP}" <<'PY'
import struct
import sys
from pathlib import Path

step = int(sys.argv[1])
Path("tests/benchmark_schedule/d24_adamw_step_i64.bin").write_bytes(struct.pack("<q", step))
print(f"adamw_schedule_step={step}")
PY

ADAMW_GRAD_INPUT_DEFINES=()
if [ "${ADAMW_GRAD_ACCUM}" -gt 1 ] 2>/dev/null; then
  # gradient accumulation: consume the runtime's per-step mean gradients
  for f in \
    d24_frontier_backward_x0_mean_f32.bin \
    d24_frontier_backward_all_transition_scalars_mean_f32.bin \
    d24_frontier_backward_all_value_stream_samples_mean_f32.bin \
    d24_lm_head_weight_grad_mean_f32.bin; do
    if [ ! -f "tests/benchmark_schedule/${f}" ]; then
      echo "Missing mean gradient file for grad accumulation: ${f}"
      exit 1
    fi
  done
  ADAMW_GRAD_INPUT_DEFINES=(
    "-DADAMW_X0_GRAD_BIN=\"tests/benchmark_schedule/d24_frontier_backward_x0_mean_f32.bin\""
    "-DADAMW_TRANSITION_GRAD_BIN=\"tests/benchmark_schedule/d24_frontier_backward_all_transition_scalars_mean_f32.bin\""
    "-DADAMW_VALUE_STREAM_GRAD_BIN=\"tests/benchmark_schedule/d24_frontier_backward_all_value_stream_samples_mean_f32.bin\""
    "-DADAMW_LM_HEAD_GRAD_BIN=\"tests/benchmark_schedule/d24_lm_head_weight_grad_mean_f32.bin\""
  )
fi

echo "Building ${BENCHMARK_PREFIX} bounded AdamW optimizer test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 \
  -DADAMW_ROWS="${ADAMW_ROWS}" \
  -DADAMW_CHUNK_ROWS="${ADAMW_CHUNK_ROWS}" \
  -DSAMPLE_VALUES="${SAMPLE_VALUES}" \
  -DCONTRIBUTIONS="${CONTRIBUTIONS}" \
  -DD24_MODEL_DIM="${D24_MODEL_DIM}" \
  -DD24_BOUNDED_TOKEN_ROWS="${D24_BOUNDED_TOKEN_ROWS}" \
  -DADAMW_GRAD_ACCUM="${ADAMW_GRAD_ACCUM}" \
  "${ADAMW_GRAD_INPUT_DEFINES[@]}" \
  -DADAMW_WORLD_SIZE="${ADAMW_WORLD_SIZE}" \
  "-DADAMW_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_plan_i64.bin\"" \
  "-DADAMW_CHUNK_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_chunk_plan_i64.bin\"" \
  "-DADAMW_REDUCTION_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_gradient_reduction_plan_i64.bin\"" \
  "-DADAMW_COVERAGE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_gradient_coverage_i64.bin\"" \
  "-DADAMW_CHUNK_COVERAGE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_chunk_coverage_i64.bin\"" \
  "-DOPTIMIZER_SCHEDULE_BIN=\"${OPTIMIZER_SCHEDULE_BIN_PATH}\"" \
  "-DCONTRIBUTION_SCALES_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_gradient_contribution_scales_f32.bin\"" \
  "-DADAMW_SEED_PARAM_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_seed_param_f32.bin\"" \
  "-DADAMW_SEED_GRAD_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_seed_grad_f32.bin\"" \
  "-DADAMW_SEED_ZERO_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_seed_zero_f32.bin\"" \
  "${ADAMW_CARRY_DEFINES[@]}" \
  "${RESIDENT_DEFINES[@]}" \
  "${COMBINED_DEFINES[@]}" \
  tests/test_d24_adamw_optimizer.asm -o build/test_d24_adamw_optimizer.o
if [ "${COMBINED_OPTIMIZER_BUILD}" = "1" ]; then
  echo "Produced build/test_d24_adamw_optimizer.o for combined link (COMBINED_OPTIMIZER)."
  exit 0
fi
if [ "${FUSE_ADAMW_CHAIN_BUILD}" = "1" ]; then
  echo "Produced build/test_d24_adamw_optimizer.o for fuse-runtime chain (FUSE_ADAMW_CHAIN)."
  exit 0
fi
ld build/sys.o build/cuda.o build/test_d24_adamw_optimizer.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_d24_adamw_optimizer

echo "Running ${BENCHMARK_PREFIX} bounded AdamW optimizer test..."
rm -f \
  tests/benchmark_schedule/d24_adamw_param_gpu_f32.bin \
  tests/benchmark_schedule/d24_adamw_first_gpu_f32.bin \
  tests/benchmark_schedule/d24_adamw_second_gpu_f32.bin \
  tests/benchmark_schedule/d24_adamw_summary_i64.bin \
  tests/benchmark_schedule/d24_adamw_parameter_source_f32.bin \
  tests/benchmark_schedule/d24_adamw_reduced_parameter_grads_f32.bin
if [ "${D24_ADAMW_CARRY_STATE}" = "1" ]; then
  rm -f "${ADAMW_NEXT_CHECKPOINT_PATH}"
else
  rm -f "${ADAMW_CHECKPOINT_PATH}"
fi
./build/test_d24_adamw_optimizer

if [ "${D24_SKIP_REFERENCE_CHECKS}" = "1" ]; then
  echo "${BENCHMARK_PREFIX} bounded AdamW optimizer completed without Python reference checks."
else
  echo "Checking ${BENCHMARK_PREFIX} bounded AdamW optimizer outputs..."
  if [ "${D24_ADAMW_CARRY_STATE}" = "1" ]; then
    BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" \
      D24_ADAMW_CARRIED_CHECKPOINT="${ADAMW_CHECKPOINT_PATH}" \
      D24_ADAMW_CHECKPOINT_PATH="${ADAMW_NEXT_CHECKPOINT_PATH}" \
      D24_ADAMW_STEP="${D24_ADAMW_STEP}" \
      ./.venv/bin/python tools/check_d24_adamw_optimizer.py
  else
    BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" \
      D24_ADAMW_STEP="${D24_ADAMW_STEP}" \
      ./.venv/bin/python tools/check_d24_adamw_optimizer.py
  fi
fi

if [ "${D24_ADAMW_CARRY_STATE}" = "1" ]; then
  mv "${ADAMW_NEXT_CHECKPOINT_PATH}" "${ADAMW_CHECKPOINT_PATH}"
  echo "${BENCHMARK_PREFIX} carried AdamW checkpoint promoted: ${ADAMW_CHECKPOINT_PATH}"
fi
