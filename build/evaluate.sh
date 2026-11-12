#!/usr/bin/env bash
# Score a finite held-out token stream with the assembly/PTX forward runtime.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
usage: build/evaluate.sh PROFILE TOKENS_I32 [CHECKPOINT_SUFFIX]

Evaluate a flat little-endian int32 token file using selected model weights.
An optional suffix selects a frozen snapshot written by promote.sh. Every
next-token target is scored once, in context-sized windows. The final partial
window contributes only its valid targets. The input must contain >=2 tokens.

Prints target count, window count, mean cross entropy in nats and bits/token.
A private single-sequence evaluation executable is prepared automatically.
Training parameters, optimizer state, manifests and cursor remain selected.
HELP
  exit 0
fi
die() { echo "$*" >&2; exit 2; }
(( $# == 2 || $# == 3 )) || die "expected PROFILE TOKENS_I32 [SUFFIX]; see --help"
source_profile=$1
tokens=$2
suffix=${3:-}
[[ $source_profile =~ ^[A-Za-z0-9_]+$ && ${#source_profile} -le 95 ]] || die "invalid profile"
[[ -z $suffix || $suffix =~ ^[A-Za-z0-9_]+$ ]] || die "invalid checkpoint suffix"
[[ -f $tokens && -r $tokens ]] || die "token file is not readable: $tokens"
tokens=$(realpath -- "$tokens")
bytes=$(stat -c %s -- "$tokens")
(( bytes >= 8 && bytes % 4 == 0 )) || die "token file must contain >=2 complete int32 tokens"
source_binary=build/train_${source_profile}
[[ -x $source_binary && -f $source_binary.meta ]] || die "model is not prepared: $source_profile"
exec 8>tests/benchmark_schedule/.runtime.lock
flock 8
metadata_field() {
  awk -F= -v key="$2" '$1 == key {print $2; found=1; exit} END {if (!found) exit 1}' "$1"
}
field() { metadata_field "$source_binary.meta" "$1"; }
[[ $(field format) == baremetalchat_train_v1 && $(field profile) == "$source_profile" ]] || die "model metadata does not match profile"
[[ $(field vocab_size) == 256 && $(field real_token_embeddings) == 1 ]] || die "evaluation requires a prepared byte model"
depth=$(field depth)
dim=$(field model_dim)
context=$(field configured_seq_len)
[[ $depth =~ ^[0-9]+$ && $dim =~ ^[0-9]+$ && $context =~ ^[0-9]+$ ]] || die "invalid model dimensions"
source_schedule=tests/benchmark_schedule/${source_profile}
snapshot=${source_schedule}_runtime_manifest.bin
if [[ -n $suffix ]]; then snapshot=${source_schedule}_runtime_manifest_${suffix}.bin; fi
[[ -f $snapshot ]] || die "missing selected runtime manifest: $snapshot"

# Own every mutable evaluation path, including the runtime manifest. A killed
# evaluator cannot leave training pointed at a held-out corpus or companion.
identifier=$(printf '%s' "$source_profile" | sha256sum)
profile=${source_profile:0:64}_eval_${identifier:0:12}
binary=build/train_${profile}
ownership=$binary.source
if [[ -e $binary || -e $binary.meta || -e $ownership ]]; then
  [[ -f $ownership && $(cat "$ownership") == "$source_profile" ]] || die "evaluation companion already exists: $profile"
fi
printf '%s\n' "$source_profile" >"$ownership"
rebuild=0
if [[ ! -x $binary || ! -f $binary.meta || $source_binary -nt $binary || \
      tests/test_d24_runtime_plan_skeleton.asm -nt $binary || asm/evaluate.inc -nt $binary ]]; then
  rebuild=1
else
  for pair in "depth:$depth" "model_dim:$dim" "configured_seq_len:$context" "configured_device_batch_size:1" "gradient_accumulation_steps:1"; do
    [[ $(metadata_field "$binary.meta" "${pair%%:*}") == "${pair#*:}" ]] || rebuild=1
  done
fi
temporary=$(mktemp -d tests/benchmark_schedule/.evaluate.XXXXXX)
restore() {
  local status=$?
  trap - EXIT HUP INT TERM
  rm -rf -- "$temporary"
  exit "$status"
}
trap restore EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
if (( rebuild )); then
  env DEVICE_BATCH_SIZE=1 D24_GRAD_ACCUM_STEPS=1 MODEL_DEPTH="$depth" MODEL_DIM="$dim" CONTEXT_ROWS="$context" \
    INFERENCE_PREPARE=1 INIT_SEED="$(field initial_value_embedding_seed)" \
    D24_FORWARD_BF16=0 D24_FRONTIER_BF16=0 D24_BF16_ACT=0 D24_BLOCK_DIAG=0 \
    D24_DATALOADER_SHARD= D24_DATALOADER_SHARDS= \
    bash build/build_train.sh "$profile" 2 >"$temporary/build.log" 2>&1 || {
      cat "$temporary/build.log" >&2
      die "evaluation companion preparation failed"
    }
  printf 'evaluation_source_profile=%s\n' "$source_profile" >>"$binary.meta"
fi
schedule=tests/benchmark_schedule/${profile}
lookup=${schedule}_evaluation_lookup_i64.bin
./build/manifest lookup "$lookup" "${schedule}_adamw_plan_i64.bin" "${schedule}_layer_forward_plan_i64.bin" >&2
(( ${#lookup} < 256 )) || die "evaluation lookup path is too long"
cp -- "$snapshot" "$temporary/runtime.bin"
{ printf '%s' "$lookup"; head -c "$((256 - ${#lookup}))" /dev/zero; } | \
  dd of="$temporary/runtime.bin" bs=1 seek=2064 conv=notrunc status=none
mv -f -- "$temporary/runtime.bin" "${schedule}_runtime_manifest.bin"
record=$temporary/result.bin
if ! D24_TRAIN_RESUME=0 "./$binary" --evaluate "$tokens" "$record" >"$temporary/runtime.log" 2>&1; then
  cat "$temporary/runtime.log" >&2
  die "evaluation failed"
fi
[[ -f $record && $(stat -c %s "$record") == 64 ]] || die "missing evaluation result"
[[ $(dd if="$record" bs=1 count=8 status=none) == BMCEVAL1 ]] || die "invalid evaluation result"
read -r version targets windows rows vocab < <(od -An -v -tu8 -j8 -N40 -w40 "$record")
[[ $version == 1 && $targets == "$((bytes / 4 - 1))" && $rows == "$context" && $vocab == 256 ]] || die "evaluation result dimensions do not match request"
mean=$(od -An -v -tfD -j56 -N8 "$record" | tr -d '[:space:]')
printf 'format=baremetalchat_eval_v1\nprofile=%s\ntargets=%s\nwindows=%s\ncontext=%s\nmean_ce_nats=%s\n' \
  "$source_profile" "$targets" "$windows" "$rows" "$mean"
awk -v mean="$mean" 'BEGIN {printf "bits_per_token=%.12g\n", mean/log(2)}'
