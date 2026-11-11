#!/usr/bin/env bash
# Offline preparation and linking. The resulting ELF owns every training step.
# Usage: build/build_native_train.sh [PROFILE [STEPS [OUTPUT]]]
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
usage: build/build_native_train.sh [PROFILE [STEPS [OUTPUT]]]
defaults: native_byte_small, 2 steps, build/native_train_PROFILE

Preparation, training and generation use native tools; Python is optional for
independent validation. The linked ELF owns forward/backward/AdamW/Muon steps.

Custom byte model: set NATIVE_MODEL_DEPTH, NATIVE_MODEL_DIM and
NATIVE_CONTEXT_ROWS together. Depth must be even (4..32), width a multiple of 64
(64..1024), context 1..2048. Large configurations also need sufficient GPU memory.

Real data: set D24_DATALOADER_SHARD or comma-separated D24_DATALOADER_SHARDS
to flat little-endian int32 token files. IDs must fit the model vocabulary.
D24_DATALOADER_WINDOW defaults to the actual context rows; STRIDE defaults
to actual tokens/step. INIT_CURSOR defaults to 0. Set D24_DATALOADER_RESET=1
to remove a previously saved cursor. Paths are relative to the repository.

After building, launch real data without Python from the repository root:
  bash build/run_native_train.sh PROFILE TOKEN_SHARD...
The supported launcher uses the default output path, holds the runtime lock
and requires real token shards. A custom OUTPUT/raw ELF is an internal
diagnostic interface. build/native_manifest changes runtime paths or corpora
without Python. The adjacent .meta file records real dimensions and batch size.
HELP
  exit 0
fi
if (( $# > 3 )); then echo "too many arguments; see --help" >&2; exit 2; fi

export BENCHMARK_PREFIX=${1:-${BENCHMARK_PREFIX:-native_byte_small}}
steps=${2:-${NATIVE_TRAIN_STEPS:-2}}
output=${3:-build/native_train_${BENCHMARK_PREFIX}}
[[ $BENCHMARK_PREFIX =~ ^[a-zA-Z0-9_]+$ ]] || { echo "invalid profile name" >&2; exit 2; }
[[ $steps =~ ^[1-9][0-9]*$ && ${#steps} -le 9 ]] || { echo "steps must be a positive integer" >&2; exit 2; }
[[ -z ${D24_DATASET_TOKENS:-} ]] || {
  echo "use D24_DATALOADER_SHARD(S) for real token data; native training does not fold token IDs" >&2
  exit 2
}
if [[ -n ${NASM:-} ]]; then export PATH="$(dirname "$(command -v "$NASM")"):$PATH"; fi
command -v nasm >/dev/null || { echo "nasm not found; set NASM to its executable path" >&2; exit 2; }
mkdir -p build tests/benchmark_schedule "$(dirname "$output")"
exec 8>tests/benchmark_schedule/.native_runtime.lock
flock 8

log_dir=build/native_train_${BENCHMARK_PREFIX}_logs
mkdir -p "$log_dir"
stage() {
  local name=$1; shift
  echo "$name"
  if ! "$@" >"$log_dir/$name.log" 2>&1; then
    tail -60 "$log_dir/$name.log" >&2
    return 1
  fi
}

echo "Preparing $BENCHMARK_PREFIX for $steps native outer training steps (no Python)."
export NATIVE_EMBEDDINGS=1
for obsolete in D24_BOUNDED_TOKEN_ROWS_OVERRIDE D24_DEVICE_BATCH_SIZE_OVERRIDE; do
  [[ -z ${!obsolete:-} ]] || { echo "use NATIVE_MODEL_DEPTH, NATIVE_MODEL_DIM and NATIVE_CONTEXT_ROWS for native model dimensions" >&2; exit 2; }
done
stage schedule_tool bash build/build_native_schedule.sh
schedule_arguments=("$BENCHMARK_PREFIX" tests/benchmark_schedule)
if [[ -n ${NATIVE_MODEL_DEPTH:-}${NATIVE_MODEL_DIM:-}${NATIVE_CONTEXT_ROWS:-} ]]; then
  [[ -n ${NATIVE_MODEL_DEPTH:-} && -n ${NATIVE_MODEL_DIM:-} && -n ${NATIVE_CONTEXT_ROWS:-} ]] || {
    echo "custom models require NATIVE_MODEL_DEPTH, NATIVE_MODEL_DIM and NATIVE_CONTEXT_ROWS together" >&2
    exit 2
  }
  schedule_arguments+=("$NATIVE_MODEL_DEPTH" "$NATIVE_MODEL_DIM" "$NATIVE_CONTEXT_ROWS")
fi
stage schedule ./build/native_schedule "${schedule_arguments[@]}"
schedule=tests/benchmark_schedule/${BENCHMARK_PREFIX}
field() {
  awk -F= -v key="$1" '$1 == key { print $2; found=1; exit } END { if (!found) exit 1 }' "${schedule}_schedule_fields.txt"
}
depth=$(field depth)
dim=$(field model_dim)
vocab=$(field vocab_size)
padded_vocab=$(field padded_vocab_size)
(( vocab == padded_vocab )) || {
  echo "native token-indexed training currently requires an unpadded vocabulary; use a native_byte_* profile" >&2
  exit 2
}
stage plan_tool bash build/build_native_plan_info.sh
rows=$(./build/native_plan_info uniform "${schedule}_layer_forward_plan_i64.bin" 131 28)
forward_rows=$(./build/native_plan_info rows "${schedule}_forward_residency_plan_i64.bin" 29)
train_rows=$(od -An -v -td8 -w96 "${schedule}_microbatch_plan_i64.bin" | awk '$1==0 {n++} END {print n+0}')
(( rows > 0 && forward_rows > 1 && train_rows > 0 )) || { echo "invalid prepared training plan" >&2; exit 1; }
actual_tokens=$((rows * train_rows))
if (( steps > $(field num_iterations) )); then echo "steps exceed the prepared optimizer schedule" >&2; exit 2; fi

# Both the first forward pass and resident AdamW must see the same complete
# parameter image, including token-indexed value embeddings and lambda seeds.
stage manifest_tool bash build/build_native_manifest.sh
stage init_tool bash build/build_native_init.sh
initial=${schedule}_native_initial_parameters_f32.bin
lookup=${schedule}_value_embed_lookup_initial_i64.bin
./build/native_init "$initial" "${schedule}_adamw_plan_i64.bin" \
  "${schedule}_lm_head_seed_f32.bin" "${schedule}_resid_lambda_seed_f32.bin" \
  "${schedule}_x0_lambda_seed_f32.bin" "${NATIVE_INIT_SEED:-42}"
./build/native_manifest lookup "$lookup" "${schedule}_adamw_plan_i64.bin" "${schedule}_layer_forward_plan_i64.bin"

# The fused AdamW entry always replaces these four buffers from the runtime's
# live mean gradients before reading them. They are compile-time size holders,
# never fixture gradients used for training. No bootstrap GPU pass is needed.
zero_placeholder() {
  local bytes=$1; shift
  local name
  for name in "$@"; do
    truncate -s 0 "tests/benchmark_schedule/$name"
    truncate -s "$bytes" "tests/benchmark_schedule/$name"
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

export FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$steps FUSE_KLOOP_REAL_HEAD=1 FUSE_KLOOP_LOSS_TRACE=1
export D24_FRONTIER_SEED_FROM_MICROBATCH=1
export FUSE_RACE=1 D24_LEAN=1 D24_INRUNTIME_REDUCE=1
export D24_FORWARD_BF16=${D24_FORWARD_BF16:-0} D24_FRONTIER_BF16=${D24_FRONTIER_BF16:-0}
export D24_DP_WORLD=1 D24_DP_RANK=0
stage runtime bash build/build_native_runtime.sh
stage adamw bash build/build_native_adamw.sh
stage muon bash build/build_native_muon.sh
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld -z noexecstack build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "$output"

./build/native_manifest runtime "${schedule}_runtime_manifest.bin" "$depth" \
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
  data_mode=native_token_shards
  ./build/native_manifest dataloader "${schedule}_dataloader_manifest.bin" "$vocab" \
    "${D24_DATALOADER_WINDOW:-$rows}" "${D24_DATALOADER_STRIDE:-$actual_tokens}" \
    "${D24_DATALOADER_INIT_CURSOR:-0}" "${shards[@]}"
  if [[ ${D24_DATALOADER_RESET:-0} == 1 ]]; then rm -f "${schedule}_dataloader_cursor_i64.bin"; fi
else
  rm -f "${schedule}_dataloader_manifest.bin"
fi

{
  echo "format=baremetalchat_native_train_v1"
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
  echo "actual_context_rows=$rows"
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
  echo "initial_value_embedding_seed=${NATIVE_INIT_SEED:-42}"
  echo "data_mode=$data_mode"
  echo "manifest_configuration=initial_build_snapshot_mutable_with_native_manifest"
  echo "dataloader_manifest=${schedule}_dataloader_manifest.bin"
  for i in "${!shards[@]}"; do echo "shard_$i=${shards[$i]}"; done
  echo "runtime_manifest=${schedule}_runtime_manifest.bin"
  echo "build_python=none"
  echo "training_python=none"
  echo "checkpoint_outputs=tests/benchmark_schedule/d24_{adamw,muon_gate}_optimizer_checkpoint_f32.bin"
  echo "working_directory=$PWD"
} >"$output.meta"

echo "Built $output: depth=$depth dim=$dim vocab=$vocab context_rows=$rows actual_tokens/step=$actual_tokens data=$data_mode"
echo "Metadata: $output.meta"
if [[ $(realpath "$output") == "$PWD/build/native_train_${BENCHMARK_PREFIX}" ]]; then
  printf 'Launch from %q: bash build/run_native_train.sh %q TOKEN_SHARD...\n' "$PWD" "$BENCHMARK_PREFIX"
else
  echo "Custom diagnostic output: $output; supported launchers expect build/native_train_${BENCHMARK_PREFIX}."
fi
