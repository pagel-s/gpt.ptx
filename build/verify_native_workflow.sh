#!/usr/bin/env bash
# Real-GPU acceptance. Builds and runs in an isolated checkout; no mocked success.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then
  echo 'Real-GPU native acceptance: three isolated geometries, K=3 each.'
  echo 'Profiles: native_byte_small (4/128/32), native_byte_medium (6/192/64), native_byte_custom (8/256/128).'
  echo 'Requires NASM, ld, strace and a working CUDA GPU; native preparation/runtime need no Python.'
  echo 'The default post-run independent oracle needs .venv/bin/python with NumPy.'
  echo 'Set NATIVE_WORKFLOW_PYTHON_ORACLE=0 to run without Python or a venv.'
  echo 'Artifacts are retained in a unique /tmp/baremetalchat-native-verify.* workspace.'
  exit 0
fi
(( $# == 0 )) || { echo 'see --help' >&2; exit 2; }
origin=$PWD
profiles=(native_byte_small native_byte_medium native_byte_custom)
oracle=${NATIVE_WORKFLOW_PYTHON_ORACLE:-1}
[[ $oracle == 0 || $oracle == 1 ]] || { echo 'NATIVE_WORKFLOW_PYTHON_ORACLE must be 0 or 1' >&2; exit 2; }
if [[ $oracle == 1 ]]; then
  [[ -x $origin/.venv/bin/python ]] || { echo 'the optional post-run oracle needs .venv/bin/python with NumPy; set NATIVE_WORKFLOW_PYTHON_ORACLE=0 to omit it' >&2; exit 2; }
fi
unset NATIVE_MODEL_DEPTH NATIVE_MODEL_DIM NATIVE_CONTEXT_ROWS
unset D24_BOUNDED_TOKEN_ROWS_OVERRIDE D24_DEVICE_BATCH_SIZE_OVERRIDE D24_OVERRIDE_TARGET
unset D24_SUBSEQ_LEN D24_DATASET_TOKENS D24_DATALOADER_SHARD D24_DATALOADER_SHARDS
unset D24_DATALOADER_WINDOW D24_DATALOADER_STRIDE D24_DATALOADER_INIT_CURSOR D24_DATALOADER_RESET
unset FUSE_KLOOP_SKIP_VE_GATHER FUSE_KLOOP_SKIP_MIRROR_BUMP
unset D24_RUNTIME_PLAN_REUSE_BUILD D24_SKIP_SCHEDULE_REGEN
export D24_FORWARD_BF16=0 D24_FRONTIER_BF16=0 D24_BF16_ACT=0 D24_BLOCK_DIAG=0
export NATIVE_INIT_SEED=42
for tool in git tar strace awk od sha256sum; do command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 2; }; done
workspace=$(mktemp -d "${TMPDIR:-/tmp}/baremetalchat-native-verify.XXXXXX")
echo "Native workflow artifacts: $workspace"
# Copy tracked files from the working tree, including uncommitted tracked fixes.
# Generated models/checkpoints and existing inference snapshots are never copied.
git ls-files -z | tar --null -T - -cf - | tar -xf - -C "$workspace"
cd "$workspace"
mkdir -p report
# No venv is exposed until all three complete native workflows have finished.
assert_no_venv() {
  [[ ! -e .venv && ! -L .venv ]] || { echo 'a venv became visible during native preparation/runtime' >&2; exit 1; }
}
trace_runtime() {
  local name=$1; shift
  assert_no_venv
  if ! strace -f -qq -s 4096 -e trace=execve,execveat -o "report/$name.execve" "$@" >"report/$name.stdout" 2>"report/$name.stderr"; then
    tail -60 "report/$name.stdout" >&2
    tail -60 "report/$name.stderr" >&2
    echo "native workflow stage failed: $name (artifacts retained in $workspace)" >&2
    exit 1
  fi
  cat "report/$name.stdout" "report/$name.stderr" >"report/$name.log"
  if grep -Ei 'execve(at)?\([^\"]*"([^"/]*/)*python[^"/]*"' "report/$name.execve"; then
    echo "Python was executed inside native stage $name" >&2
    exit 1
  fi
  assert_no_venv
}
field() { awk -F= -v key="$2" '$1==key {print $2; found=1; exit} END {if(!found) exit 1}' "$1"; }
qword() { od -An -v -tu8 -j"$2" -N8 "$1" | tr -d '[:space:]'; }
assert_no_materialized_fixtures() {
  local name
  for name in train_corpus val_corpus corpus slice tokens_ref targets_ref; do
    [[ ! -e tests/benchmark_schedule/d24_microbatch_${name}_i32.bin ]] || {
      echo "native workflow unexpectedly materialized microbatch fixture: $name" >&2; exit 1;
    }
  done
  [[ ! -e tests/benchmark_schedule/d24_microbatch_meta_i64.bin ]] || {
    echo 'native workflow unexpectedly materialized microbatch metadata' >&2; exit 1;
  }
}
assert_no_materialized_fixtures
for profile in "${profiles[@]}"; do
  if [[ $profile == native_byte_custom ]]; then
    export NATIVE_MODEL_DEPTH=8 NATIVE_MODEL_DIM=256 NATIVE_CONTEXT_ROWS=128
  else
    unset NATIVE_MODEL_DEPTH NATIVE_MODEL_DIM NATIVE_CONTEXT_ROWS
  fi
  echo "Preparing and verifying $profile (three real optimizer steps)."
  trace_runtime "$profile.build" bash build/build_native_train.sh "$profile" 3
  assert_no_materialized_fixtures
  trace_runtime "$profile.tokens_build" bash build/build_native_byte_tokens.sh
  meta=build/native_train_${profile}.meta
  [[ $(field "$meta" data_mode) == unconfigured && $(field "$meta" build_python) == none && $(field "$meta" training_python) == none ]] || {
    echo 'native build metadata must identify unconfigured real data and no build/runtime Python' >&2; exit 1;
  }
  rows=$(field "$meta" actual_context_rows)
  if [[ $profile == native_byte_custom ]]; then
    [[ $(field "$meta" depth) == 8 && $(field "$meta" model_dim) == 256 && $rows == 128 ]] || {
      echo 'custom model geometry must be 8 layers, width 256, context 128' >&2; exit 1;
    }
  fi
  stride=$(field "$meta" actual_tokens_per_step)
  total=$((rows + 7))
  initial=$((total - 3))
  : >"report/$profile.corpus.bin"
  for ((i=0; i<total; i++)); do
    printf -v oct '%03o' "$(((65 + i*17) % 256))"
    printf '%b' "\\$oct" >>"report/$profile.corpus.bin"
  done
  trace_runtime "$profile.encode" ./build/byte_tokens encode "report/$profile.corpus.bin" "report/$profile.corpus_i32.bin"
  split=$((rows / 2 + 1))
  dd if="report/$profile.corpus_i32.bin" of="report/$profile.shard1.bin" bs=4 count="$split" status=none
  dd if="report/$profile.corpus_i32.bin" of="report/$profile.shard2.bin" bs=4 skip="$split" status=none
  base=tests/benchmark_schedule/${profile}
  receipt=tests/benchmark_schedule/d24_native_checkpoint_receipt.bin
  adamw=tests/benchmark_schedule/d24_adamw_optimizer_checkpoint_f32.bin
  muon=tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin
  cursor=${base}_dataloader_cursor_i64.bin
  rm -f "$receipt" "$adamw" "$muon" "$cursor" "${cursor}.tmp"
  trace_runtime "$profile.train" env D24_DATALOADER_INIT_CURSOR="$initial" D24_DATALOADER_STRIDE="$stride" \
    bash build/run_native_train.sh "$profile" "report/$profile.shard1.bin" "report/$profile.shard2.bin"
  [[ $(grep -Ec "execve\(\"([^\"]*/)?build/native_train_${profile}\".*= 0" "report/$profile.train.execve") == 1 ]] || { echo 'training must execute exactly one native ELF' >&2; exit 1; }
  awk '$1=="KLOOP_STEP_CE_x1e6" {if(NF!=2 || $2!~/^[0-9]+$/ || $2>1e12) exit 1; n++; sum+=$2} END {if(n!=3) exit 1; printf "mean_native_train_ce=%.9g\n",sum/n/1e6}' "report/$profile.train.log"
  [[ -s $adamw && -s $muon && $(stat -c %s "$receipt") == 312 && $(dd if="$receipt" bs=1 count=8 status=none) == BMCNAT01 && $(qword "$receipt" 8) == 3 ]] || { echo 'missing/faulty fresh checkpoints or receipt' >&2; exit 1; }
  cmp -s <(dd if="$receipt" bs=1 skip=16 count=256 status=none) <(printf '%s' "$profile"; head -c "$((256-${#profile}))" /dev/zero)
  offset=272
  for key in depth model_dim head_dim vocab_size actual_context_rows; do
    [[ $(qword "$receipt" "$offset") == "$(field "$meta" "$key")" ]] || { echo "receipt dimension mismatch: $key" >&2; exit 1; }
    offset=$((offset + 8))
  done
  [[ $(stat -c %s "$cursor") == 40 && $(dd if="$cursor" bs=1 count=8 status=none) == D24DLCUR ]] || { echo 'invalid native cursor record' >&2; exit 1; }
  [[ $(qword "$cursor" 8) == "$(((initial + 3*stride) % total))" && $(qword "$cursor" 16) == "$(((initial + 2*stride) % total))" && $(qword "$cursor" 32) == "$total" ]] || { echo 'native cursor advance/wrap mismatch' >&2; exit 1; }
  cp "$receipt" "report/$profile.receipt.bin"
  cp "$adamw" "report/$profile.adamw.checkpoint.bin"
  cp "$muon" "report/$profile.muon.checkpoint.bin"
  sha256sum "$receipt" "$adamw" "$muon" "$cursor" >"report/$profile.training_state.sha256"
  trace_runtime "$profile.promote" bash build/promote_native_checkpoint.sh "$profile" verified3 3
  printf bar >"report/$profile.prompt.bin"
  for mode in decode replay; do
    trace_runtime "$profile.$mode" env NATIVE_GENERATION_MODE="$mode" \
      bash build/run_native_generate.sh "$profile" "report/$profile.prompt.bin" 4 verified3
    [[ $(grep -Ec "execve\(\"([^\"]*/)?build/native_train_${profile}\".*= 0" "report/$profile.$mode.execve") == 1 ]] || { echo 'generation must execute exactly one native ELF' >&2; exit 1; }
    [[ $(wc -c <"report/$profile.$mode.stdout") == 4 ]] || { echo 'generation did not emit four raw bytes' >&2; exit 1; }
    cp "${base}_generated_tokens_i64.bin" "report/$profile.$mode.tokens.bin"
    cp "${base}_generation_logits_f32.bin" "report/$profile.$mode.logits.bin"
    sha256sum -c "report/$profile.training_state.sha256" >"report/$profile.$mode.state_check.log"
  done
  cmp "report/$profile.decode.tokens.bin" "report/$profile.replay.tokens.bin"
  expected=$((4 * $(field "$meta" padded_vocab_size)))
  paste <(od -An -v -tf4 -w4 "report/$profile.decode.logits.bin") <(od -An -v -tf4 -w4 "report/$profile.replay.logits.bin") | \
    awk -v expected="$expected" 'function abs(x){return x<0?-x:x} {if(NF!=2 || tolower($0)~/nan|inf/) exit 1; n++; d=abs($1-$2); scale=abs($1)>abs($2)?abs($1):abs($2); if(d>0.002*(1+scale)) exit 1; if(d>worst)worst=d} END {if(n!=expected)exit 1; print "decode_replay_max_abs_diff="worst}'
  assert_no_materialized_fixtures
done
unset NATIVE_MODEL_DEPTH NATIVE_MODEL_DIM NATIVE_CONTEXT_ROWS
assert_no_venv
if [[ $oracle == 1 ]]; then
  ln -s "$origin/.venv" .venv
  for profile in "${profiles[@]}"; do
    ./.venv/bin/python tools/check_native_workflow.py "$profile" report | tee "report/$profile.independent_oracle.log"
  done
fi
echo "NATIVE WORKFLOW VERIFIED: three geometries, real K=3 training, cursor wrap, checkpoints/receipt, native promotion, decode/replay and no Python preparation/runtime execution."
echo "Artifacts retained in $workspace/report"
