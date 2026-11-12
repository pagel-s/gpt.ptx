#!/usr/bin/env bash
# Run an already prepared resident training ELF.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
usage: build/train.sh PROFILE [--resume] [TOKEN_SHARD...]

Run the existing build/train_PROFILE executable for the step count
recorded in its .meta file. Use --resume to continue the last complete
training checkpoint, including optimizer state, schedule and data position.
TOKEN_SHARD inputs are flat little-endian int32 token IDs within the model's
vocabulary. Omit shards to use the current dataloader manifest.

Prepare raw text with:
  ./build/byte_tokens encode corpus.txt corpus_i32.bin

Optional dataloader settings for supplied shards:
  D24_DATALOADER_WINDOW       (default: actual context rows)
  D24_DATALOADER_STRIDE       (default: actual processed tokens per step)
  D24_DATALOADER_INIT_CURSOR  (default: 0)
  D24_DATALOADER_RESET=1      (default: 0, preserve saved cursor)

Changing shard paths/configuration while a saved cursor exists requires an explicit
reset. The executable writes checkpoints and the data cursor.
Shared runtime files are serialized with .runtime.lock for the whole run.
HELP
  exit 0
fi
die() { echo "$*" >&2; exit 2; }
(( $# >= 1 )) || die "expected PROFILE [TOKEN_SHARD...]; see --help"
profile=$1
shift
export D24_TRAIN_RESUME=0
if [[ ${1:-} == --resume ]]; then
  export D24_TRAIN_RESUME=1
  shift
  [[ ${D24_DATALOADER_RESET:-0} == 0 ]] || die "--resume cannot be combined with D24_DATALOADER_RESET"
fi
[[ $profile =~ ^[A-Za-z0-9_]+$ && ${#profile} -le 95 ]] || die "profile name must contain 1..95 letters, digits, or underscores"
(( $# <= 16 )) || die "at most 16 token shards are supported"
binary=build/train_${profile}
[[ -x $binary && -f $binary.meta ]] || die "model is not prepared; run: bash build/build_train.sh $profile 2"
[[ -x build/manifest ]] || die "missing manifest tool; run: bash build/build_manifest.sh"
exec 8>tests/benchmark_schedule/.runtime.lock
flock 8

field() {
  awk -F= -v key="$1" '$1 == key {print $2; found=1; exit} END {if (!found) exit 1}' "$binary.meta"
}
positive_integer() { [[ $1 =~ ^[1-9][0-9]*$ && ${#1} -le 18 ]]; }
nonnegative_integer() { [[ $1 =~ ^[0-9]+$ && ${#1} -le 18 ]]; }
[[ $(field format) == baremetalchat_train_v1 && $(field profile) == "$profile" ]] || die "model metadata does not match $profile"
if [[ $D24_TRAIN_RESUME == 1 && $(field optimizer_resume || true) != 1 ]]; then
  die "prepared model does not support --resume; rebuild it with: bash build/build_train.sh $profile STEPS"
fi
vocab=$(field vocab_size)
rows=$(field actual_context_rows)
tokens=$(field actual_tokens_per_step)
steps=$(field steps)
for value in "$vocab" "$rows" "$tokens" "$steps"; do
  positive_integer "$value" || die "invalid dimensions or step count in $binary.meta"
done
[[ $(field real_head_training) == 1 ]] || die "the model must be prepared with real-head training enabled"
[[ $(field real_token_embeddings) == 1 ]] || die "rebuild the model with token-embedding input enabled"
reset=${D24_DATALOADER_RESET:-0}
[[ $reset == 0 || $reset == 1 ]] || die "D24_DATALOADER_RESET must be 0 or 1"

schedule=tests/benchmark_schedule/${profile}
loader=${schedule}_dataloader_manifest.bin
cursor=${schedule}_dataloader_cursor_i64.bin
generation=${schedule}_generation_manifest.bin
temporary=
trap 'if [[ -n $temporary ]]; then rm -f -- "$temporary"; fi' EXIT
if (( $# > 0 )); then
  window=${D24_DATALOADER_WINDOW:-$rows}
  stride=${D24_DATALOADER_STRIDE:-$tokens}
  initial_cursor=${D24_DATALOADER_INIT_CURSOR:-0}
  positive_integer "$window" && positive_integer "$stride" && nonnegative_integer "$initial_cursor" || die "invalid dataloader window, stride or initial cursor"
  temporary=$(mktemp tests/benchmark_schedule/.loader.XXXXXX)
  ./build/manifest dataloader "$temporary" "$vocab" "$window" "$stride" "$initial_cursor" "$@"
  if [[ ( -f $cursor || $D24_TRAIN_RESUME == 1 ) && $reset == 0 ]] && ! cmp -s -- "$temporary" "$loader"; then
    die "the shard paths/configuration changed while a saved cursor exists; set D24_DATALOADER_RESET=1 to start it explicitly"
  fi
  if [[ $D24_TRAIN_RESUME == 1 ]]; then
    rm -f -- "$temporary"
  else
    mv -f -- "$temporary" "$loader"
  fi
  temporary=
else
  [[ -f $loader ]] || die "no dataloader is configured; pass flat int32 TOKEN_SHARD files"
  [[ $(wc -c <"$loader") == 4144 && $(dd if="$loader" bs=1 count=8 status=none) == D24DLMF2 ]] || die "invalid dataloader manifest; pass token shards to replace it"
  loader_vocab=$(od -An -tu8 -j8 -N8 "$loader" | tr -d '[:space:]')
  [[ $loader_vocab == "$vocab" ]] || die "dataloader vocabulary does not match the prepared model"
fi
if [[ $reset == 1 ]]; then rm -f -- "$cursor" "${cursor}.tmp"; fi
if [[ $D24_TRAIN_RESUME == 0 ]]; then rm -f -- "$generation"; fi
echo "Training: profile=$profile compiled_steps=$steps actual_tokens/step=$tokens vocabulary=$vocab" >&2
# Replace the launcher: the ELF owns all repeated steps and inherits fd 8's lock.
exec "./$binary"
