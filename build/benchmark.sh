#!/usr/bin/env bash
# Matched training-step scaling sweep in an isolated source copy.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
usage: build/benchmark.sh [OUTPUT_DIRECTORY]
Requires CUDA PyTorch, NumPy and Matplotlib in BENCHMARK_PYTHON.
Defaults: F32, batch 1, context 128, 10 warmup steps, 30 measured steps,
3 repetitions, and depths/widths 4:128 6:192 8:256 12:384 16:512.

Settings: BENCHMARK_PYTHON, BENCHMARK_CONTEXT, BENCHMARK_WARMUP,
BENCHMARK_STEPS, BENCHMARK_REPEATS, BENCHMARK_SIZES, BENCHMARK_COMPILE=0|1.
Outputs: per-step JSON records, results.json, results.csv and a scaling plot.
HELP
  exit 0
fi
(( $# <= 1 )) || { echo 'see --help' >&2; exit 2; }
origin=$PWD
git diff --quiet && git diff --cached --quiet || { echo 'commit tracked source changes before recording a benchmark revision' >&2; exit 2; }
python=${BENCHMARK_PYTHON:-$origin/.venv/bin/python}
[[ $python == /* ]] || python=$origin/$python
[[ -x $python ]] || { echo 'set BENCHMARK_PYTHON to the benchmark environment executable' >&2; exit 2; }
context=${BENCHMARK_CONTEXT:-128}
warmup=${BENCHMARK_WARMUP:-10}
samples=${BENCHMARK_STEPS:-30}
repeats=${BENCHMARK_REPEATS:-3}
compiled=${BENCHMARK_COMPILE:-1}
for number in "$context" "$warmup" "$samples" "$repeats"; do
  [[ $number =~ ^[1-9][0-9]*$ && ${#number} -le 5 ]] || { echo 'benchmark counts must be positive integers' >&2; exit 2; }
done
[[ $compiled == 0 || $compiled == 1 ]] || { echo 'BENCHMARK_COMPILE must be 0 or 1' >&2; exit 2; }
read -r -a sizes <<<"${BENCHMARK_SIZES:-4:128 6:192 8:256 12:384 16:512}"
(( ${#sizes[@]} > 0 )) || { echo 'provide depth:width pairs' >&2; exit 2; }
for size in "${sizes[@]}"; do
  [[ $size =~ ^[1-9][0-9]?:[1-9][0-9]{1,3}$ ]] || { echo "invalid geometry: $size" >&2; exit 2; }
done
output=${1:-build/benchmark_$(date +%Y%m%d_%H%M%S)_$$}
mkdir -p "$output"
output=$(realpath "$output")
mkdir -p "$output/data" "$output/logs"
export MPLCONFIGDIR=$output/cache/matplotlib
export TORCHINDUCTOR_CACHE_DIR=$output/cache/inductor
export TRITON_CACHE_DIR=$output/cache/triton
revision=$(git rev-parse HEAD)
workspace=$(mktemp -d "${TMPDIR:-/tmp}/baremetalchat-benchmark.XXXXXX")
git ls-files -z | tar --null -T - -cf - | tar -xf - -C "$workspace"
cd "$workspace"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
if [[ -n ${NASM:-} ]]; then export PATH="$(dirname "$(command -v "$NASM")"):$PATH"; fi
unset FUSE_PROFILE MODEL_DEPTH MODEL_DIM CONTEXT_ROWS
unset D24_DATALOADER_SHARD D24_DATALOADER_SHARDS D24_DATALOADER_WINDOW
unset D24_DATALOADER_STRIDE D24_DATALOADER_INIT_CURSOR D24_SUBSEQ_LEN
unset D24_DATASET_TOKENS D24_BOUNDED_TOKEN_ROWS_OVERRIDE D24_DEVICE_BATCH_SIZE_OVERRIDE
export D24_FORWARD_BF16=0 D24_FRONTIER_BF16=0 D24_BF16_ACT=0 D24_BLOCK_DIAG=0 INIT_SEED=42
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$output/hardware.csv"
printf 'revision=%s\nworkspace=%s\n' "$revision" "$workspace" > "$output/run.txt"
lscpu > "$output/cpu.txt"
uname -a > "$output/system.txt"
bash build/build_tokens.sh > "$output/logs/tokens.log" 2>&1
pattern=('\307' '\121' '\351' '\052' '\307' '\263' '\121' '\015' '\351' '\263' '\052')
for ((i=0; i<context; i++)); do printf '%b' "${pattern[i % ${#pattern[@]}]}"; done > "$output/corpus.bin"
./build/byte_tokens encode "$output/corpus.bin" "$output/corpus_i32.bin"
for size in "${sizes[@]}"; do
  depth=${size%:*}; width=${size#*:}
  profile=bench_${depth}_${width}_${context}
  export MODEL_DEPTH=$depth MODEL_DIM=$width CONTEXT_ROWS=$context
  echo "$profile: prepare and validate one training step"
  BENCHMARK=0 bash build/build_train.sh "$profile" 1 > "$output/logs/$profile.prepare.log" 2>&1
  D24_DATALOADER_RESET=1 bash build/train.sh "$profile" "$output/corpus_i32.bin" \
    > "$output/logs/$profile.check.log" 2>&1
  common=("$profile" "$output/corpus_i32.bin" --warmup "$warmup" --steps "$samples" --repeats "$repeats" --checkpoint-check --revision "$revision")
  echo "$profile: PyTorch eager"
  "$python" tools/benchmark.py torch "${common[@]}" --output "$output/data/$profile.torch_eager.json" \
    > "$output/logs/$profile.torch_eager.log" 2>&1
  if [[ $compiled == 1 ]]; then
    echo "$profile: PyTorch compiled"
    "$python" tools/benchmark.py torch "${common[@]}" --compile --output "$output/data/$profile.torch_compile.json" \
      > "$output/logs/$profile.torch_compile.log" 2>&1
  fi
  echo "$profile: assembly/PTX"
  BENCHMARK=1 bash build/build_train.sh "$profile" "$((warmup + samples + 1))" \
    > "$output/logs/$profile.build.log" 2>&1
  timing_logs=()
  for ((repeat=0; repeat<repeats; repeat++)); do
    log=$output/logs/$profile.assembly.$repeat.log
    D24_DATALOADER_RESET=1 bash build/train.sh "$profile" "$output/corpus_i32.bin" > "$log" 2>&1
    timing_logs+=("$log")
  done
  "$python" tools/benchmark.py assembly "$profile" "${timing_logs[@]}" --warmup "$warmup" --steps "$samples" \
    --revision "$revision" --output "$output/data/$profile.assembly.json" > "$output/logs/$profile.assembly.summary.log"
done
"$python" tools/benchmark.py plot "$output" --output "$output/training-performance.svg"
echo "Benchmark results: $output"
