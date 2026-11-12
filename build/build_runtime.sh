#!/usr/bin/env bash
# Internal object builder; build_train.sh prepares and links the model.
set -euo pipefail
cd "$(dirname "$0")/.."
(( $# == 0 )) || { echo 'run build/build_train.sh to prepare a model' >&2; exit 2; }
: "${BENCHMARK_PREFIX:?expected a prepared profile}"
for flag in TOKEN_EMBEDDINGS FUSE_KLOOP FUSE_RACE D24_FRONTIER_SEED_FROM_MICROBATCH D24_INRUNTIME_REDUCE D24_LEAN; do
  [[ ${!flag:-0} == 1 ]] || { echo "$flag=1 is required for compilation" >&2; exit 2; }
done
[[ ${FUSE_KLOOP_STEPS:-} =~ ^[1-9][0-9]*$ && ${#FUSE_KLOOP_STEPS} -le 9 ]] || { echo 'expected positive FUSE_KLOOP_STEPS' >&2; exit 2; }
[[ ${D24_DP_WORLD:-1} == 1 && ${D24_DP_RANK:-0} == 0 ]] || { echo 'compilation requires one GPU process' >&2; exit 2; }

BUILD_VALUES=$(bash tools/build_info.sh runtime "$BENCHMARK_PREFIX")
eval "$BUILD_VALUES"
(( D24_BATCH_SIZE >= 1 && D24_BATCH_SIZE <= 64 && D24_SEQ_LEN >= 1 && D24_SEQ_LEN <= 2048 \
   && D24_BOUNDED_TOKEN_ROWS == D24_BATCH_SIZE * D24_SEQ_LEN \
   && MICRO_TOKEN_COUNT_VALUE == D24_BOUNDED_TOKEN_ROWS && D24_BOUNDED_TOKEN_ROWS <= 65536 )) || {
  echo 'prepared batch, context and token-row dimensions disagree' >&2; exit 2;
}
source_bytes=$(bash tools/build_info.sh source-bytes "$BENCHMARK_PREFIX")
defines=(
  -DTOKEN_EMBEDDINGS -DFUSE_MUON -DFUSE_ADAMW -DFUSE_KLOOP -DFUSE_RACE
  "-DFUSE_KLOOP_STEPS=$FUSE_KLOOP_STEPS" "-DFUSE_KLOOP_SOURCE_BYTES=$source_bytes"
)
[[ ${BENCHMARK:-0} != 1 || ${FUSE_PROFILE:-0} != 1 ]] || {
  echo 'BENCHMARK and FUSE_PROFILE are separate instrumentation modes' >&2; exit 2;
}
for flag in D24_BF16_ACT D24_BLOCK_DIAG D24_DP_TRACE FUSE_PROFILE BENCHMARK FUSE_KLOOP_DUMP FUSE_KLOOP_LOSS_TRACE FUSE_KLOOP_FAIL_TRACE; do
  if [[ ${!flag:-0} == 1 ]]; then defines+=("-D$flag"); fi
done
for flag in D24_SUBSEQ_LEN D24_DP_WORLD D24_DP_RANK D24_DP_ADAMW_ALLREDUCE D24_DP_RING; do
  if [[ -n ${!flag:-} ]]; then defines+=("-D$flag=${!flag}"); fi
done
mkdir -p build
if [[ ${EVALUATION_PREPARE:-0} != 1 ]]; then
  : > tests/benchmark_schedule/d24_lean_mode.marker
fi
"${NASM:-nasm}" -Iasm/ -f elf64 \
  -DBENCHMARK_PREFIX="$BENCHMARK_PREFIX" \
  -DD24_LAYER_COUNT="$D24_LAYER_COUNT" \
  -DD24_BATCH_SIZE="$D24_BATCH_SIZE" \
  -DD24_SEQ_LEN="$D24_SEQ_LEN" \
  -DD24_HIDDEN_DIM="$D24_HIDDEN_DIM" \
  -DD24_HEAD_DIM="$D24_HEAD_DIM" \
  -DD24_VOCAB_SIZE="$D24_VOCAB_SIZE" \
  -DLM_HEAD_BOUND_VOCAB="$LM_HEAD_BOUND_VOCAB" \
  -DTOPOLOGY_ROWS="$TOPOLOGY_ROWS" \
  -DACTIVATION_WORKSPACE_PLAN_ROWS="$ACTIVATION_WORKSPACE_PLAN_ROWS" \
  -DLAYER_PARAM_INDEX_ROWS="$LAYER_PARAM_INDEX_ROWS" \
  -DALL_LAYER_FORWARD_PLAN_ROWS="$ALL_LAYER_FORWARD_PLAN_ROWS" \
  -DFORWARD_RESIDENCY_ROWS="$FORWARD_RESIDENCY_ROWS" \
  -DPARAMETER_STAGE_PLAN_ROWS="$PARAMETER_STAGE_PLAN_ROWS" \
  -DFRONTIER_PARAMETER_STREAM_ROWS="$FRONTIER_PARAMETER_STREAM_ROWS" \
  -DMICRO_TOKEN_COUNT_VALUE="$MICRO_TOKEN_COUNT_VALUE" \
  -DMICRO_SMOKE_ROW="$MICRO_SMOKE_ROW" \
  -DD24_BOUNDED_TOKEN_ROWS="$D24_BOUNDED_TOKEN_ROWS" \
  -DD24_FRONTIER_SEED_FROM_MICROBATCH=1 \
  -DD24_FORWARD_BF16="${D24_FORWARD_BF16:-0}" \
  -DD24_FRONTIER_BF16="${D24_FRONTIER_BF16:-0}" \
  -DD24_INRUNTIME_REDUCE=1 "${defines[@]}" \
  tests/test_d24_runtime_plan_skeleton.asm -o build/test_d24_runtime_plan_skeleton_fusemuon.o
echo 'Built build/test_d24_runtime_plan_skeleton_fusemuon.o'
