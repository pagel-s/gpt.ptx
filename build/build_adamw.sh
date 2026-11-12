#!/usr/bin/env bash
# Build the resident AdamW object for build_train.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
(( $# == 0 )) || { echo 'run build/build_train.sh to prepare a model' >&2; exit 2; }
: "${BENCHMARK_PREFIX:?expected a prepared profile}"
for flag in TOKEN_EMBEDDINGS FUSE_KLOOP FUSE_RACE FUSE_KLOOP_REAL_HEAD; do
  [[ ${!flag:-0} == 1 ]] || { echo "$flag=1 is required for compilation" >&2; exit 2; }
done
[[ ${FUSE_KLOOP_STEPS:-} =~ ^[1-9][0-9]*$ && ${#FUSE_KLOOP_STEPS} -le 9 ]] || { echo 'expected positive FUSE_KLOOP_STEPS' >&2; exit 2; }
BUILD_VALUES=$(bash tools/build_info.sh adamw "$BENCHMARK_PREFIX")
eval "$BUILD_VALUES"
if [[ ${EVALUATION_PREPARE:-0} != 1 ]]; then
  ./build/plan_info step tests/benchmark_schedule/d24_adamw_step_i64.bin 1
fi
defines=(
  -DTOKEN_EMBEDDINGS -DFUSE_ADAMW_CHAIN -DFUSE_ADAMW -DFUSE_KLOOP -DFUSE_KLOOP_REAL_HEAD
  "-DFUSE_KLOOP_STEPS=$FUSE_KLOOP_STEPS"
)
if [[ ${FUSE_PROFILE:-0} == 1 ]]; then defines+=(-DFUSE_PROFILE); fi
if [[ ${EVALUATION_PREPARE:-0} == 1 ]]; then
  defines+=(
    "-DADAMW_X0_GRAD_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_d24_frontier_backward_x0_f32.bin\""
    "-DADAMW_TRANSITION_GRAD_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_d24_frontier_backward_all_transition_scalars_f32.bin\""
    "-DADAMW_VALUE_STREAM_GRAD_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_d24_frontier_backward_all_value_stream_samples_f32.bin\""
    "-DADAMW_LM_HEAD_GRAD_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_d24_lm_head_weight_grad_sample_f32.bin\""
  )
elif (( ADAMW_GRAD_ACCUM > 1 )); then
  defines+=(
    '-DADAMW_X0_GRAD_BIN="tests/benchmark_schedule/d24_frontier_backward_x0_mean_f32.bin"'
    '-DADAMW_TRANSITION_GRAD_BIN="tests/benchmark_schedule/d24_frontier_backward_all_transition_scalars_mean_f32.bin"'
    '-DADAMW_VALUE_STREAM_GRAD_BIN="tests/benchmark_schedule/d24_frontier_backward_all_value_stream_samples_mean_f32.bin"'
    '-DADAMW_LM_HEAD_GRAD_BIN="tests/benchmark_schedule/d24_lm_head_weight_grad_mean_f32.bin"'
  )
fi
mkdir -p build
"${NASM:-nasm}" -Iasm/ -f elf64 \
  -DADAMW_ROWS="$ADAMW_ROWS" \
  -DADAMW_CHUNK_ROWS="$ADAMW_CHUNK_ROWS" \
  -DSAMPLE_VALUES="$SAMPLE_VALUES" \
  -DCONTRIBUTIONS="$CONTRIBUTIONS" \
  -DD24_MODEL_DIM="$D24_MODEL_DIM" \
  -DD24_VOCAB_SIZE="$D24_VOCAB_SIZE" \
  -DD24_BOUNDED_TOKEN_ROWS="$D24_BOUNDED_TOKEN_ROWS" \
  -DADAMW_GRAD_ACCUM="$ADAMW_GRAD_ACCUM" \
  -DADAMW_WORLD_SIZE="$ADAMW_WORLD_SIZE" \
  "-DADAMW_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_plan_i64.bin\"" \
  "-DADAMW_CHUNK_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_chunk_plan_i64.bin\"" \
  "-DADAMW_REDUCTION_PLAN_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_gradient_reduction_plan_i64.bin\"" \
  "-DADAMW_COVERAGE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_gradient_coverage_i64.bin\"" \
  "-DADAMW_CHUNK_COVERAGE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_chunk_coverage_i64.bin\"" \
  "-DOPTIMIZER_SCHEDULE_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_optimizer_schedule_f32.bin\"" \
  "-DCONTRIBUTION_SCALES_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_gradient_contribution_scales_f32.bin\"" \
  "-DADAMW_SEED_PARAM_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_seed_param_f32.bin\"" \
  "-DADAMW_SEED_GRAD_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_seed_grad_f32.bin\"" \
  "-DADAMW_SEED_ZERO_BIN=\"tests/benchmark_schedule/${BENCHMARK_PREFIX}_adamw_seed_zero_f32.bin\"" \
  "${defines[@]}" tests/test_d24_adamw_optimizer.asm -o build/test_d24_adamw_optimizer.o
echo 'Built build/test_d24_adamw_optimizer.o'
