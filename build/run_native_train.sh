#!/usr/bin/env bash
# Run an already prepared resident training ELF; no Python or rebuild.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
usage: build/run_native_train.sh PROFILE [TOKEN_SHARD...]

Run the existing build/native_train_PROFILE executable for the step count
recorded in its .meta file. This command never builds or invokes Python.
TOKEN_SHARD inputs are flat little-endian int32 token IDs within the model's
vocabulary. Without shard arguments, use the current native dataloader manifest.

For native_byte_* profiles, prepare raw text with:
  ./build/byte_tokens encode corpus.txt corpus_i32.bin

Optional dataloader settings for supplied shards:
  D24_DATALOADER_WINDOW       (default: actual context rows)
  D24_DATALOADER_STRIDE       (default: actual processed tokens per step)
  D24_DATALOADER_INIT_CURSOR  (default: 0)
  D24_DATALOADER_RESET=1      (default: 0, preserve saved cursor)

Changing shard paths/configuration while a saved cursor exists requires an explicit
reset. Checkpoint and cursor writes remain owned by the native executable.
Shared runtime files are serialized with .native_runtime.lock for the whole run.
HELP
  exit 0
fi
die() { echo "$*" >&2; exit 2; }
(( $# >= 1 )) || die "expected PROFILE [TOKEN_SHARD...]; see --help"
profile=$1
shift
[[ $profile =~ ^[A-Za-z0-9_]+$ ]] || die "invalid profile name"
(( $# <= 16 )) || die "at most 16 token shards are supported"
binary=build/native_train_${profile}
[[ -x $binary && -f $binary.meta ]] || die "model is not prepared; run: bash build/build_native_train.sh $profile 2"
[[ -x build/native_manifest ]] || die "missing native manifest tool; run: bash build/build_native_manifest.sh"
exec 8>tests/benchmark_schedule/.native_runtime.lock
flock 8

field() {
  awk -F= -v key="$1" '$1 == key {print $2; found=1; exit} END {if (!found) exit 1}' "$binary.meta"
}
positive_integer() { [[ $1 =~ ^[1-9][0-9]*$ && ${#1} -le 18 ]]; }
nonnegative_integer() { [[ $1 =~ ^[0-9]+$ && ${#1} -le 18 ]]; }
[[ $(field format) == baremetalchat_native_train_v1 && $(field profile) == "$profile" ]] || die "native model metadata does not match $profile"
vocab=$(field vocab_size)
rows=$(field actual_context_rows)
tokens=$(field actual_tokens_per_step)
steps=$(field steps)
for value in "$vocab" "$rows" "$tokens" "$steps"; do
  positive_integer "$value" || die "invalid dimensions or step count in $binary.meta"
done
[[ $(field real_head_training) == 1 ]] || die "the native model must be prepared with real-head training enabled"
[[ $(field real_token_embeddings) == 1 ]] || die "rebuild the native model with token-embedding input enabled"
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
  temporary=$(mktemp tests/benchmark_schedule/.native_loader.XXXXXX)
  ./build/native_manifest dataloader "$temporary" "$vocab" "$window" "$stride" "$initial_cursor" "$@"
  if [[ -f $cursor && $reset == 0 ]] && ! cmp -s -- "$temporary" "$loader"; then
    die "the shard paths/configuration changed while a saved cursor exists; set D24_DATALOADER_RESET=1 to start it explicitly"
  fi
  mv -f -- "$temporary" "$loader"
  temporary=
else
  [[ -f $loader ]] || die "no native dataloader is configured; pass flat int32 TOKEN_SHARD files"
  [[ $(wc -c <"$loader") == 4144 && $(dd if="$loader" bs=1 count=8 status=none) == D24DLMF2 ]] || die "invalid native dataloader manifest; pass token shards to replace it"
  loader_vocab=$(od -An -tu8 -j8 -N8 "$loader" | tr -d '[:space:]')
  [[ $loader_vocab == "$vocab" ]] || die "dataloader vocabulary does not match the prepared model"
fi
if [[ $reset == 1 ]]; then rm -f -- "$cursor" "${cursor}.tmp"; fi
rm -f -- "$generation"
echo "Native training: profile=$profile compiled_steps=$steps actual_tokens/step=$tokens vocabulary=$vocab" >&2
# Replace the launcher: the ELF owns all repeated steps and inherits fd 8's lock.
exec "./$binary"
