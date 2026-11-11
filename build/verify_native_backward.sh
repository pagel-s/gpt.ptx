#!/usr/bin/env bash
# Isolated real-GPU K=1 run followed by independent float64 finite differences.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then
  echo 'usage: build/verify_native_backward.sh [native_byte_small|native_byte_medium]'
  echo 'Requires the offline NumPy venv, NASM, ld, strace and a working CUDA GPU.'
  echo 'The isolated native K=1 process runs with no Python; the NumPy CE/gradient oracle runs after it exits.'
  echo 'Artifacts are retained in /tmp/baremetalchat-native-backward.*.'
  exit 0
fi
(( $# <= 1 )) || { echo 'see --help' >&2; exit 2; }
profile=${1:-native_byte_small}
[[ $profile == native_byte_small || $profile == native_byte_medium ]] || { echo 'expected native_byte_small or native_byte_medium' >&2; exit 2; }
origin=$PWD
unset D24_BOUNDED_TOKEN_ROWS_OVERRIDE D24_DEVICE_BATCH_SIZE_OVERRIDE D24_OVERRIDE_TARGET
unset D24_SUBSEQ_LEN D24_DATASET_TOKENS D24_DATALOADER_SHARD D24_DATALOADER_SHARDS
unset D24_DATALOADER_WINDOW D24_DATALOADER_STRIDE D24_DATALOADER_INIT_CURSOR D24_DATALOADER_RESET
unset FUSE_KLOOP_SKIP_VE_GATHER FUSE_KLOOP_SKIP_MIRROR_BUMP
export D24_FORWARD_BF16=0 D24_FRONTIER_BF16=0 D24_BF16_ACT=0 D24_BLOCK_DIAG=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for tool in git tar strace; do command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 2; }; done
[[ -x .venv/bin/python ]] || { echo 'offline preparation and post-run validation need .venv/bin/python' >&2; exit 2; }
workspace=$(mktemp -d "${TMPDIR:-/tmp}/baremetalchat-native-backward.XXXXXX")
echo "Native backward artifacts: $workspace"
git ls-files -z | tar --null -T - -cf - | tar -xf - -C "$workspace"
ln -s "$origin/.venv" "$workspace/.venv"
cd "$workspace"
mkdir report
if ! bash build/build_native_train.sh "$profile" 1 >report/build.log 2>&1; then tail -60 report/build.log >&2; exit 1; fi
bash build/build_native_byte_tokens.sh >report/tokens_build.log 2>&1
# IDs above context length, repeated nonadjacently, with a nontrivial target
# shift and period coprime to both supported context lengths.
: >report/corpus.bin
for ((repeat=0; repeat<7; repeat++)); do
  printf '\307\121\351\052\307\263\121\015\351\263\052' >>report/corpus.bin
done
./build/byte_tokens encode report/corpus.bin report/corpus_i32.bin
if ! strace -f -qq -s 4096 -e trace=execve -o report/train.execve \
  env D24_DATALOADER_RESET=1 bash build/run_native_train.sh "$profile" report/corpus_i32.bin \
  >report/train.stdout 2>report/train.stderr; then
  cat report/train.stdout report/train.stderr >&2; exit 1
fi
if grep -Ei 'execve\("([^"/]*\/)*python[^"/]*"' report/train.execve; then echo 'native training executed Python' >&2; exit 1; fi
[[ $(grep -Ec "execve\(\"([^\"]*/)?build/native_train_${profile}\".*= 0" report/train.execve) == 1 ]] || { echo 'expected exactly one native training ELF' >&2; exit 1; }
cat report/train.stdout report/train.stderr >report/train.log
[[ $(grep -c '^KLOOP_STEP_CE_x1e6 ' report/train.log) == 1 ]] || { echo 'expected exactly one optimizer step' >&2; exit 1; }
./.venv/bin/python tools/check_native_backward.py "$profile" report/corpus_i32.bin --json report/backward.json | tee report/backward.log
echo "Artifacts retained in $workspace/report"
