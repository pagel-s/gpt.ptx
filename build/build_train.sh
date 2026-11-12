#!/usr/bin/env bash
# Offline preparation and linking. The resulting ELF owns every training step.
# Usage: build/build_train.sh [PROFILE [STEPS [OUTPUT]]]
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
usage: build/build_train.sh [PROFILE [STEPS [OUTPUT]]]
defaults: small, 2 steps, build/train_PROFILE

Prepare model plans and initial weights, then link the training executable.
The executable runs forward, backward, AdamW and Muon updates.

Custom byte model: set MODEL_DEPTH, MODEL_DIM and
CONTEXT_ROWS together. Depth must be even (4..32), width a multiple of 64
(64..1024), context 1..2048. Large configurations also need sufficient GPU memory.
DEVICE_BATCH_SIZE=1..64 selects simultaneous sequences. D24_GRAD_ACCUM_STEPS=1..64
selects device batches per optimizer update. Their product with CONTEXT_ROWS is
the tokens per update; device batch * context is limited to 65536 rows.

Data: set D24_DATALOADER_SHARD or comma-separated D24_DATALOADER_SHARDS
to flat little-endian int32 token files. IDs must fit the model vocabulary.
D24_DATALOADER_WINDOW defaults to the actual context rows; STRIDE defaults
to actual tokens/step. INIT_CURSOR defaults to 0. Set D24_DATALOADER_RESET=1
to remove a previously saved cursor. Paths are relative to the repository.

After building, launch training from the repository root:
  bash build/train.sh PROFILE TOKEN_SHARD...
The supported launcher uses the default output path, holds the runtime lock
and requires real token shards. A custom OUTPUT/raw ELF is an internal
diagnostic interface. build/manifest configures runtime paths and corpora.
The adjacent .meta file records dimensions and batch size.
HELP
  exit 0
fi
if (( $# > 3 )); then echo "too many arguments; see --help" >&2; exit 2; fi

export BENCHMARK_PREFIX=${1:-${BENCHMARK_PREFIX:-small}}
steps=${2:-${TRAIN_STEPS:-2}}
output=${3:-build/train_${BENCHMARK_PREFIX}}
[[ $BENCHMARK_PREFIX =~ ^[a-zA-Z0-9_]+$ && ${#BENCHMARK_PREFIX} -le 95 ]] || { echo "profile name must contain 1..95 letters, digits, or underscores" >&2; exit 2; }
[[ $steps =~ ^[1-9][0-9]*$ && ${#steps} -le 9 ]] || { echo "steps must be a positive integer" >&2; exit 2; }
[[ -z ${D24_DATASET_TOKENS:-} ]] || {
  echo "use D24_DATALOADER_SHARD(S) to select token data" >&2
  exit 2
}
if [[ -n ${NASM:-} ]]; then export PATH="$(dirname "$(command -v "$NASM")"):$PATH"; fi
command -v nasm >/dev/null || { echo "nasm not found; set NASM to its executable path" >&2; exit 2; }
mkdir -p build tests/benchmark_schedule "$(dirname "$output")"
# A generation launcher may prepare its inference executable while holding
# this same open-file-description lock. Reuse the inherited descriptor.
if [[ ! /proc/self/fd/8 -ef tests/benchmark_schedule/.runtime.lock ]]; then
  exec 8>tests/benchmark_schedule/.runtime.lock
fi
flock 8

log_dir=build/train_${BENCHMARK_PREFIX}_logs
mkdir -p "$log_dir"
stage() {
  local name=$1; shift
  echo "$name"
  if ! "$@" >"$log_dir/$name.log" 2>&1; then
    tail -60 "$log_dir/$name.log" >&2
    return 1
  fi
}

echo "Preparing $BENCHMARK_PREFIX for $steps training steps."
export TOKEN_EMBEDDINGS=1
for obsolete in D24_BOUNDED_TOKEN_ROWS_OVERRIDE D24_DEVICE_BATCH_SIZE_OVERRIDE; do
  [[ -z ${!obsolete:-} ]] || { echo "use MODEL_DEPTH, MODEL_DIM and CONTEXT_ROWS for model dimensions" >&2; exit 2; }
done
stage schedule_tool bash build/build_schedule.sh
schedule_arguments=("$BENCHMARK_PREFIX" tests/benchmark_schedule)
if [[ -n ${MODEL_DEPTH:-}${MODEL_DIM:-}${CONTEXT_ROWS:-} ]]; then
  [[ -n ${MODEL_DEPTH:-} && -n ${MODEL_DIM:-} && -n ${CONTEXT_ROWS:-} ]] || {
    echo "custom models require MODEL_DEPTH, MODEL_DIM and CONTEXT_ROWS together" >&2
    exit 2
  }
  schedule_arguments+=("$MODEL_DEPTH" "$MODEL_DIM" "$CONTEXT_ROWS")
fi
stage schedule ./build/schedule "${schedule_arguments[@]}"
schedule=tests/benchmark_schedule/${BENCHMARK_PREFIX}
field() {
  awk -F= -v key="$1" '$1 == key { print $2; found=1; exit } END { if (!found) exit 1 }' "${schedule}_schedule_fields.txt"
}
depth=$(field depth)
dim=$(field model_dim)
vocab=$(field vocab_size)
padded_vocab=$(field padded_vocab_size)
(( vocab == padded_vocab )) || {
  echo "token-indexed training requires an unpadded vocabulary" >&2
  exit 2
}
stage plan_tool bash build/build_plan_info.sh
rows=$(./build/plan_info uniform "${schedule}_layer_forward_plan_i64.bin" 131 28)
context=$(field seq_len)
device_batch=$(field device_batch_size)
forward_rows=$(./build/plan_info rows "${schedule}_forward_residency_plan_i64.bin" 29)
train_rows=$(od -An -v -td8 -w96 "${schedule}_microbatch_plan_i64.bin" | awk '$1==0 {n++} END {print n+0}')
(( rows > 0 && forward_rows > 1 && train_rows > 0 )) || { echo "invalid prepared training plan" >&2; exit 1; }
(( rows == context * device_batch )) || { echo "device batch does not match prepared token rows" >&2; exit 1; }
actual_tokens=$((rows * train_rows))
if (( steps > $(field num_iterations) )); then echo "steps exceed the prepared optimizer schedule" >&2; exit 2; fi

# Both the first forward pass and resident AdamW must see the same complete
# parameter image, including token-indexed value embeddings and lambda seeds.
stage manifest_tool bash build/build_manifest.sh
stage init_tool bash build/build_init.sh
initial=${schedule}_initial_parameters_f32.bin
lookup=${schedule}_value_embed_lookup_initial_i64.bin
./build/init "$initial" "${schedule}_adamw_plan_i64.bin" \
  "${schedule}_lm_head_seed_f32.bin" "${schedule}_resid_lambda_seed_f32.bin" \
  "${schedule}_x0_lambda_seed_f32.bin" "${INIT_SEED:-42}"
./build/manifest lookup "$lookup" "${schedule}_adamw_plan_i64.bin" "${schedule}_layer_forward_plan_i64.bin"

# The fused AdamW entry always replaces these four buffers from the runtime's
# live mean gradients before reading them. They provide compile-time sizes.
zero_placeholder() {
  local bytes=$1; shift
  local name prefix=
  if [[ ${INFERENCE_PREPARE:-0} == 1 ]]; then prefix=${BENCHMARK_PREFIX}_; fi
  for name in "$@"; do
    truncate -s 0 "tests/benchmark_schedule/${prefix}${name}"
    truncate -s "$bytes" "tests/benchmark_schedule/${prefix}${name}"
  done
}
zero_placeholder "$((padded_vocab * dim * 4))" \
  d24_frontier_backward_x0_f32.bin d24_frontier_backward_x0_mean_f32.bin
zero_placeholder "$(((forward_rows - 1) * 2 * 4))" \
  d24_frontier_backward_all_transition_scalars_f32.bin d24_frontier_backward_all_transition_scalars_mean_f32.bin
zero_placeholder "$((forward_rows * padded_vocab * dim * 4))" \
  d24_frontier_backward_all_value_stream_samples_f32.bin d24_frontier_backward_all_value_stream_samples_mean_f32.bin
zero_placeholder "$((padded_vocab * dim * 4))" \
  d24_lm_head_weight_grad_sample_f32.bin d24_lm_head_weight_grad_mean_f32.bin

export FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$steps FUSE_KLOOP_REAL_HEAD=1
if [[ ${BENCHMARK:-0} == 1 ]]; then
  export FUSE_KLOOP_LOSS_TRACE=0
else
  export FUSE_KLOOP_LOSS_TRACE=1
fi
export D24_FRONTIER_SEED_FROM_MICROBATCH=1
export FUSE_RACE=1 D24_LEAN=1 D24_INRUNTIME_REDUCE=1
export D24_FORWARD_BF16=${D24_FORWARD_BF16:-0} D24_FRONTIER_BF16=${D24_FRONTIER_BF16:-0}
export D24_DP_WORLD=1 D24_DP_RANK=0
stage runtime bash build/build_runtime.sh
stage adamw bash build/build_adamw.sh
stage muon bash build/build_muon.sh
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld -z noexecstack build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "$output"

./build/manifest runtime "${schedule}_runtime_manifest.bin" "$depth" \
  "" "" "" "" "" "" "" "$initial" "$lookup"
rm -f "${schedule}_generation_manifest.bin"
shards=()
if [[ -n ${D24_DATALOADER_SHARDS:-} ]]; then
  IFS=, read -r -a shards <<<"$D24_DATALOADER_SHARDS"
elif [[ -n ${D24_DATALOADER_SHARD:-} ]]; then
  shards=("$D24_DATALOADER_SHARD")
fi
data_mode=unconfigured
if (( ${#shards[@]} > 0 )); then
  data_mode=token_shards
  ./build/manifest dataloader "${schedule}_dataloader_manifest.bin" "$vocab" \
    "${D24_DATALOADER_WINDOW:-$context}" "${D24_DATALOADER_STRIDE:-$actual_tokens}" \
    "${D24_DATALOADER_INIT_CURSOR:-0}" "${shards[@]}"
  if [[ ${D24_DATALOADER_RESET:-0} == 1 ]]; then rm -f "${schedule}_dataloader_cursor_i64.bin"; fi
elif [[ -f ${schedule}_dataloader_manifest.bin ]]; then
  # Rebuilding only the invocation step count must retain the configured corpus
  # so the new executable can resume its atomic training checkpoint.
  data_mode=token_shards
else
  rm -f "${schedule}_dataloader_manifest.bin"
fi

{
  echo "format=baremetalchat_train_v1"
  echo "optimizer_resume=1"
  echo "profile=$BENCHMARK_PREFIX"
  echo "binary=$output"
  echo "steps=$steps"
  echo "depth=$depth"
  echo "model_dim=$dim"
  echo "head_dim=$(field head_dim)"
  echo "heads=$(field n_head)"
  echo "vocab_size=$vocab"
  echo "padded_vocab_size=$padded_vocab"
  echo "total_params=$(field total_params)"
  echo "configured_seq_len=$(field seq_len)"
  echo "actual_context_rows=$context"
  echo "actual_token_rows=$rows"
  echo "gradient_accumulation_steps=$train_rows"
  echo "configured_device_batch_size=$(field device_batch_size)"
  echo "configured_world_size=$(field world_size)"
  echo "runtime_gpu_processes=1"
  echo "train_plan_rows=$train_rows"
  echo "configured_tokens_per_step=$(field total_batch_size)"
  echo "actual_tokens_per_step=$actual_tokens"
  echo "forward_bf16=$D24_FORWARD_BF16"
  echo "frontier_bf16=$D24_FRONTIER_BF16"
  echo "real_head_training=1"
  echo "real_token_embeddings=1"
  echo "token_indexed_embedding_gradients=1"
  echo "initial_parameters=$initial"
  echo "initial_value_embedding_seed=${INIT_SEED:-42}"
  echo "data_mode=$data_mode"
  echo "manifest_configuration=initial_build_snapshot_mutable_with_manifest"
  echo "dataloader_manifest=${schedule}_dataloader_manifest.bin"
  for i in "${!shards[@]}"; do echo "shard_$i=${shards[$i]}"; done
  echo "runtime_manifest=${schedule}_runtime_manifest.bin"
  echo "preparation=assembly"
  echo "implementation=assembly_ptx"
  echo "checkpoint_outputs=tests/benchmark_schedule/d24_{adamw,muon_gate}_optimizer_checkpoint_f32.bin"
  echo "working_directory=$PWD"
} >"$output.meta"

echo "Built $output: depth=$depth dim=$dim vocab=$vocab context=$context device_batch=$device_batch accumulation=$train_rows actual_tokens/step=$actual_tokens data=$data_mode"
echo "Metadata: $output.meta"
if [[ $(realpath "$output") == "$PWD/build/train_${BENCHMARK_PREFIX}" ]]; then
  printf 'Launch from %q: bash build/train.sh %q TOKEN_SHARD...\n' "$PWD" "$BENCHMARK_PREFIX"
else
  echo "Custom diagnostic output: $output; supported launchers expect build/train_${BENCHMARK_PREFIX}."
fi
