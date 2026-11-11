#!/usr/bin/env bash
# Internal resident Muon object builder; no standalone execution or fixtures.
set -euo pipefail
cd "$(dirname "$0")/.."
(( $# == 0 )) || { echo 'run build/build_native_train.sh to prepare a model' >&2; exit 2; }
: "${BENCHMARK_PREFIX:?expected a prepared native profile}"
for flag in NATIVE_EMBEDDINGS FUSE_KLOOP FUSE_RACE; do
  [[ ${!flag:-0} == 1 ]] || { echo "$flag=1 is required for native compilation" >&2; exit 2; }
done
[[ ${FUSE_KLOOP_STEPS:-} =~ ^[1-9][0-9]*$ && ${#FUSE_KLOOP_STEPS} -le 9 ]] || { echo 'expected positive FUSE_KLOOP_STEPS' >&2; exit 2; }
NATIVE_BUILD_VALUES=$(bash tools/native_build_info.sh muon "$BENCHMARK_PREFIX")
eval "$NATIVE_BUILD_VALUES"
./build/native_plan_info step tests/benchmark_schedule/d24_muon_step_i64.bin 1
source=tests/benchmark_schedule/${BENCHMARK_PREFIX}_frontier_parameter_source_f32.bin
[[ -f $source ]] || { echo "missing prepared parameter source: $source" >&2; exit 2; }
defines=(-DFUSE_MUON -DFUSE_KLOOP "-DFUSE_KLOOP_STEPS=$FUSE_KLOOP_STEPS")
if [[ ${FUSE_PROFILE:-0} == 1 ]]; then defines+=(-DFUSE_PROFILE); fi
mkdir -p build
"${NASM:-nasm}" -Iasm/ -f elf64 \
  -DPLAN_ROWS="$PLAN_ROWS" \
  -DGATE_DIM0="$GATE_DIM0" \
  -DGATE_DIM1="$GATE_DIM1" \
  -DGATE_VALUES="$GATE_VALUES" \
  -DFACTOR_VALUES="$FACTOR_VALUES" \
  -DGATE_POLAR_TALL="$GATE_POLAR_TALL" \
  -DGATE_VARIANCE_TALL="$GATE_VARIANCE_TALL" \
  -DGROUP_ID="$GROUP_ID" \
  -DLARGE_DIM="$LARGE_DIM" \
  -DMAX_DIM="$MAX_DIM" \
  -DMATRIX_PLAN_ROWS="$MATRIX_PLAN_ROWS" \
  -DMUON_RESIDENT_STEPS=1 \
  "-DMUON_GATE_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_muon_gate_plan_i64.bin\"" \
  "-DMUON_MATRIX_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_muon_matrix_plan_i64.bin\"" \
  "-DOPTIMIZER_SCHEDULE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_optimizer_schedule_f32.bin\"" \
  "-DPARAMETER_SOURCE_BIN=\"$source\"" \
  "${defines[@]}" tests/test_d24_muon_gate_optimizer.asm -o build/test_d24_muon_gate_optimizer.o
echo 'Built build/test_d24_muon_gate_optimizer.o'
