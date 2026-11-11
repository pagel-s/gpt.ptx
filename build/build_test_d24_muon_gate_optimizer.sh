#!/bin/bash
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX:-}"
D24_SKIP_REFERENCE_CHECKS="${D24_SKIP_REFERENCE_CHECKS:-0}"
D24_MUON_CARRY_STATE="${D24_MUON_CARRY_STATE:-0}"
D24_MUON_STEP="${D24_MUON_STEP:-1}"
COMBINED_OPTIMIZER_BUILD="${COMBINED_OPTIMIZER_BUILD:-0}"
FUSE_MUON_BUILD="${FUSE_MUON_BUILD:-0}"
COMBINED_DEFINES=()
if [ "${COMBINED_OPTIMIZER_BUILD}" = "1" ]; then
  # produce the Muon .o only (entry renamed to muon_optimizer_entry); the
  # combined harness links it after the AdamW .o. No standalone link/run here.
  COMBINED_DEFINES+=("-DCOMBINED_OPTIMIZER")
  D24_SKIP_REFERENCE_CHECKS=1
fi
if [ "${FUSE_MUON_BUILD}" = "1" ]; then
  # produce the Muon .o only (entry muon_fused_entry, grad from fuse_grad_devptr
  # via device copy); the fuse driver/runtime links it. No standalone link/run.
  COMBINED_DEFINES+=("-DFUSE_MUON")
  D24_SKIP_REFERENCE_CHECKS=1
  if [ "${FUSE_KLOOP:-0}" = "1" ]; then
    # K-step loop: one resident step per outer iteration, promote to the runtime's
    # d_frontier_source, jmp back for the next step (final step writes back + exits).
    COMBINED_DEFINES+=("-DFUSE_KLOOP" "-DFUSE_KLOOP_STEPS=${FUSE_KLOOP_STEPS:-1}")
    if [ "${FUSE_PROFILE:-0}" = "1" ]; then COMBINED_DEFINES+=("-DFUSE_PROFILE"); fi
  fi
fi
if [ "${MUON_RESIDENT_STEPS:-1}" -gt 1 ] 2>/dev/null; then
  # the resident binary applies N steps internally and its output is the single
  # final checkpoint; the per-step Python checker models one step, so resident
  # correctness is asserted by the resident-vs-sequential byte-diff harness.
  D24_SKIP_REFERENCE_CHECKS=1
fi
MUON_CHECKPOINT_PATH="tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin"
MUON_NEXT_CHECKPOINT_PATH="tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_next_f32.bin"
MUON_CARRY_DEFINES=()
if [ "${D24_MUON_CARRY_STATE}" = "1" ]; then
  if [ ! -f "${MUON_CHECKPOINT_PATH}" ]; then
    echo "cannot carry Muon state; missing ${MUON_CHECKPOINT_PATH}" >&2
    exit 1
  fi
  MUON_CARRY_DEFINES+=("-DMUON_CARRIED_CHECKPOINT_BIN=\"${MUON_CHECKPOINT_PATH}\"")
  MUON_CARRY_DEFINES+=("-DMUON_CHECKPOINT_OUT_BIN=\"${MUON_NEXT_CHECKPOINT_PATH}\"")
  # the Python Muon checkers model a single step from the frontier source; a
  # carried multi-step run is verified by the sibling carry harness instead.
  D24_SKIP_REFERENCE_CHECKS=1
fi
# the runtime selects the schedule step from the full table via this step file
./.venv/bin/python - "${D24_MUON_STEP}" <<'PY'
import struct, sys
from pathlib import Path
Path("tests/benchmark_schedule/d24_muon_step_i64.bin").write_bytes(struct.pack("<q", int(sys.argv[1])))
PY
FRONTIER_PARAMETER_SOURCE="tests/benchmark_schedule/${BENCHMARK_PREFIX}_frontier_parameter_source_f32.bin"
if [ -n "${D24_FRONTIER_SOURCE_SUFFIX}" ]; then
  FRONTIER_PARAMETER_SOURCE="tests/benchmark_schedule/${BENCHMARK_PREFIX}_frontier_parameter_source_${D24_FRONTIER_SOURCE_SUFFIX}_f32.bin"
fi
if [ ! -f "${FRONTIER_PARAMETER_SOURCE}" ]; then
  echo "missing frontier parameter source: ${FRONTIER_PARAMETER_SOURCE}" >&2
  exit 1
fi

if [ "${D24_REUSE_D24_GRADIENTS:-0}" = "1" ]; then
  echo "Reusing existing ${BENCHMARK_PREFIX} gradients and reduced matrix image..."
else
  echo "Generating authoritative ${BENCHMARK_PREFIX} gradients..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./build/build_test_d24_runtime_plan_skeleton.sh

  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./build/build_test_d24_gradient_reduction.sh
fi

eval "$(
  ./.venv/bin/python - "${BENCHMARK_PREFIX}" <<'PY'
from pathlib import Path
import sys

import numpy as np

prefix = sys.argv[1]
root = Path("tests/benchmark_schedule")
gate_path = root / f"{prefix}_muon_gate_plan_i64.bin"
matrix_path = root / f"{prefix}_muon_matrix_plan_i64.bin"
topology_path = root / f"{prefix}_topology_meta_i64.bin"
for path in (gate_path, matrix_path, topology_path):
    if not path.exists():
        raise SystemExit(f"missing Muon build input: {path}")
gate = np.fromfile(gate_path, dtype=np.int64).reshape(-1, 15)
matrix = np.fromfile(matrix_path, dtype=np.int64).reshape(-1, 15)
topology = np.fromfile(topology_path, dtype=np.int64)
first = gate[0]
if not np.all(gate[:, 10] == first[10]) or not np.all(gate[:, 11] == first[11]):
    raise SystemExit(f"{prefix} gate plan has mixed gate shapes")
if not np.all(gate[:, 12] == first[12]):
    raise SystemExit(f"{prefix} gate plan has mixed optimizer groups")
if not np.all(gate[:, 13] == first[13]) or not np.all(gate[:, 14] == first[14]):
    raise SystemExit(f"{prefix} gate plan has mixed Muon orientation flags")
large_dim = int(topology[1])
print(f"PLAN_ROWS={gate.shape[0]}")
print(f"GATE_DIM0={int(first[10])}")
print(f"GATE_DIM1={int(first[11])}")
print(f"GATE_VALUES={int(first[8])}")
print(f"FACTOR_VALUES={int(first[9])}")
print(f"GATE_POLAR_TALL={int(first[13])}")
print(f"GATE_VARIANCE_TALL={int(first[14])}")
print(f"GROUP_ID={int(first[12])}")
print(f"LARGE_DIM={large_dim}")
print(f"MAX_DIM={4 * large_dim}")
print(f"MATRIX_PLAN_ROWS={matrix.shape[0]}")
PY
)"

echo "Building ${BENCHMARK_PREFIX} Muon gate optimizer test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 \
  -DPLAN_ROWS="${PLAN_ROWS}" \
  -DGATE_DIM0="${GATE_DIM0}" \
  -DGATE_DIM1="${GATE_DIM1}" \
  -DGATE_VALUES="${GATE_VALUES}" \
  -DFACTOR_VALUES="${FACTOR_VALUES}" \
  -DGATE_POLAR_TALL="${GATE_POLAR_TALL}" \
  -DGATE_VARIANCE_TALL="${GATE_VARIANCE_TALL}" \
  -DGROUP_ID="${GROUP_ID}" \
  -DLARGE_DIM="${LARGE_DIM}" \
  -DMAX_DIM="${MAX_DIM}" \
  -DMATRIX_PLAN_ROWS="${MATRIX_PLAN_ROWS}" \
  -DMUON_RESIDENT_STEPS="${MUON_RESIDENT_STEPS:-1}" \
  "-DMUON_GATE_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_muon_gate_plan_i64.bin\"" \
  "-DMUON_MATRIX_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_muon_matrix_plan_i64.bin\"" \
  "-DOPTIMIZER_SCHEDULE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_optimizer_schedule_f32.bin\"" \
  "-DPARAMETER_SOURCE_BIN=\"${FRONTIER_PARAMETER_SOURCE}\"" \
  "${MUON_CARRY_DEFINES[@]}" \
  "${COMBINED_DEFINES[@]}" \
  tests/test_d24_muon_gate_optimizer.asm -o build/test_d24_muon_gate_optimizer.o
if [ "${COMBINED_OPTIMIZER_BUILD}" = "1" ]; then
  echo "Produced build/test_d24_muon_gate_optimizer.o for combined link (COMBINED_OPTIMIZER)."
  exit 0
fi
if [ "${FUSE_MUON_BUILD}" = "1" ]; then
  echo "Produced build/test_d24_muon_gate_optimizer.o for fuse link (FUSE_MUON)."
  exit 0
fi
ld build/sys.o build/cuda.o build/test_d24_muon_gate_optimizer.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_d24_muon_gate_optimizer

if [ "${D24_MUON_BUILD_ONLY:-0}" = "1" ]; then
  echo "${BENCHMARK_PREFIX} Muon gate optimizer build completed."
  exit 0
fi

echo "Running ${BENCHMARK_PREFIX} Muon gate optimizer test..."
rm -f \
  tests/benchmark_schedule/d24_muon_gate_param_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_gate_momentum_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_gate_second_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_gate_update_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_large_param_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_large_momentum_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_large_second_gpu_f32.bin \
  tests/benchmark_schedule/d24_muon_large_update_gpu_f32.bin
if [ "${D24_MUON_CARRY_STATE}" = "1" ]; then
  rm -f "${MUON_NEXT_CHECKPOINT_PATH}"
else
  rm -f "${MUON_CHECKPOINT_PATH}"
fi
./build/test_d24_muon_gate_optimizer

if [ "${D24_SKIP_REFERENCE_CHECKS}" = "1" ]; then
  echo "${BENCHMARK_PREFIX} Muon gate optimizer completed without Python reference checks."
else
  echo "Checking ${BENCHMARK_PREFIX} Muon gate optimizer outputs..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX}" ./.venv/bin/python tools/check_d24_muon_gate_optimizer.py

  echo "Checking ${BENCHMARK_PREFIX} representative full-size Muon output against CUDA reference..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX}" ./.venv/bin/python tools/check_d24_muon_large_optimizer.py

  echo "Checking all ${BENCHMARK_PREFIX} Muon matrix rows and wide/tall CUDA references..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX}" ./.venv/bin/python tools/check_d24_muon_all_optimizer.py
fi

if [ "${D24_MUON_CARRY_STATE}" = "1" ]; then
  mv "${MUON_NEXT_CHECKPOINT_PATH}" "${MUON_CHECKPOINT_PATH}"
  echo "${BENCHMARK_PREFIX} carried Muon checkpoint promoted: ${MUON_CHECKPOINT_PATH}"
fi
