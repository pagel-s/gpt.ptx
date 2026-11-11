#!/usr/bin/env bash
# Isolated real-GPU K=1 run followed by independent float64 finite differences.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then
  echo 'usage: build/verify_native_backward.sh [native_byte_small|native_byte_medium|native_byte_CUSTOM]'
  echo 'Custom profiles require NATIVE_MODEL_DEPTH, NATIVE_MODEL_DIM and NATIVE_CONTEXT_ROWS together.'
  echo 'Requires NASM, ld, strace and a working CUDA GPU; preparation and training need no Python.'
  echo 'The post-run independent CE/gradient oracle needs .venv/bin/python with NumPy.'
  echo 'Artifacts are retained in /tmp/baremetalchat-native-backward.*.'
  exit 0
fi
(( $# <= 1 )) || { echo 'see --help' >&2; exit 2; }
profile=${1:-native_byte_small}
[[ $profile =~ ^native_byte_[A-Za-z0-9_]+$ && ${#profile} -le 95 ]] || { echo 'expected a safe native_byte_* profile name of at most 95 characters' >&2; exit 2; }
if [[ $profile == native_byte_small || $profile == native_byte_medium ]]; then
  unset NATIVE_MODEL_DEPTH NATIVE_MODEL_DIM NATIVE_CONTEXT_ROWS
else
  [[ -n ${NATIVE_MODEL_DEPTH:-} && -n ${NATIVE_MODEL_DIM:-} && -n ${NATIVE_CONTEXT_ROWS:-} ]] || {
    echo 'custom profiles require NATIVE_MODEL_DEPTH, NATIVE_MODEL_DIM and NATIVE_CONTEXT_ROWS together' >&2; exit 2;
  }
fi
origin=$PWD
unset D24_BOUNDED_TOKEN_ROWS_OVERRIDE D24_DEVICE_BATCH_SIZE_OVERRIDE D24_OVERRIDE_TARGET
unset D24_SUBSEQ_LEN D24_DATASET_TOKENS D24_DATALOADER_SHARD D24_DATALOADER_SHARDS
unset D24_DATALOADER_WINDOW D24_DATALOADER_STRIDE D24_DATALOADER_INIT_CURSOR D24_DATALOADER_RESET
unset FUSE_KLOOP_SKIP_VE_GATHER FUSE_KLOOP_SKIP_MIRROR_BUMP
export D24_FORWARD_BF16=0 D24_FRONTIER_BF16=0 D24_BF16_ACT=0 D24_BLOCK_DIAG=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for tool in git tar strace awk; do command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 2; }; done
[[ -x $origin/.venv/bin/python ]] || { echo 'the post-run independent oracle needs .venv/bin/python with NumPy' >&2; exit 2; }
workspace=$(mktemp -d "${TMPDIR:-/tmp}/baremetalchat-native-backward.XXXXXX")
echo "Native backward artifacts: $workspace"
git ls-files -z | tar --null -T - -cf - | tar -xf - -C "$workspace"
cd "$workspace"
mkdir report
assert_no_venv() {
  [[ ! -e .venv && ! -L .venv ]] || { echo 'a venv became visible during native preparation/training' >&2; exit 1; }
}
trace_native() {
  local name=$1; shift
  assert_no_venv
  if ! strace -f -qq -s 4096 -e trace=execve,execveat -o "report/$name.execve" "$@" \
    >"report/$name.stdout" 2>"report/$name.stderr"; then
    tail -60 "report/$name.stdout" >&2
    tail -60 "report/$name.stderr" >&2
    echo "native backward stage failed: $name (artifacts retained in $workspace)" >&2
    exit 1
  fi
  cat "report/$name.stdout" "report/$name.stderr" >"report/$name.log"
  if grep -Ei 'execve(at)?\([^\"]*"([^"/]*\/)*python[^"/]*"' "report/$name.execve"; then
    echo "Python was executed inside native stage $name" >&2; exit 1
  fi
  assert_no_venv
}
trace_native build bash build/build_native_train.sh "$profile" 1
trace_native tokens_build bash build/build_native_byte_tokens.sh
rows=$(awk -F= '$1=="actual_context_rows" {print $2; found=1; exit} END {if(!found)exit 1}' "build/native_train_${profile}.meta")
[[ $rows =~ ^[1-9][0-9]*$ && ${#rows} -le 9 ]] || { echo 'invalid prepared context rows' >&2; exit 1; }
# Repeated nonadjacent token IDs and shifted targets distinguish token-indexed
# gradients from positional fixtures. Keep the stream longer than the context.
: >report/corpus.bin
repetitions=$(((rows + 11) / 11))
for ((repeat=0; repeat<repetitions; repeat++)); do
  printf '\307\121\351\052\307\263\121\015\351\263\052' >>report/corpus.bin
done
trace_native encode ./build/byte_tokens encode report/corpus.bin report/corpus_i32.bin
trace_native train env D24_DATALOADER_RESET=1 bash build/run_native_train.sh "$profile" report/corpus_i32.bin
[[ $(grep -Ec "execve\(\"([^\"]*/)?build/native_train_${profile}\".*= 0" report/train.execve) == 1 ]] || { echo 'expected exactly one native training ELF' >&2; exit 1; }
[[ $(grep -c '^KLOOP_STEP_CE_x1e6 ' report/train.log) == 1 ]] || { echo 'expected exactly one optimizer step' >&2; exit 1; }
ln -s "$origin/.venv" .venv
./.venv/bin/python tools/check_native_backward.py "$profile" report/corpus_i32.bin --json report/backward.json | tee report/backward.log
echo "Artifacts retained in $workspace/report"
