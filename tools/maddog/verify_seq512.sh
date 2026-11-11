#!/bin/bash
# seq512 byte-identity verifier, run ON maddog. Copy this, tools/maddog/fuse_stub.asm
# and a candidate.patch into /mnt/STORAGE7/sebastian/, then:
#   BASE=<baseline-sha> bash verify_seq512.sh
# Runs the standalone RACE runtime (fwd -> bwd -> reduce) twice, baseline vs
# candidate, and compares the six handoff artifacts.
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

ROOT=/mnt/STORAGE7/sebastian
MAIN=$ROOT/minimalgpt_tc
BASE=${BASE:?set BASE to the baseline commit}
DEV=${DEV:-1}
TS=$(date -u +%Y%m%dT%H%M%SZ)
WT=$ROOT/minimalgpt_tc_verify_$TS

ARTIFACTS="d24_frontier_reduced_parameter_grads_f32.bin
d24_frontier_backward_x0_mean_f32.bin
d24_frontier_backward_all_transition_scalars_mean_f32.bin
d24_frontier_backward_all_value_stream_samples_mean_f32.bin
d24_lm_head_weight_grad_mean_f32.bin
d24_train_ce_loss_mean.bin"

echo "=== preparing worktree at $BASE ==="
cd "$MAIN"
git fetch origin --quiet
git worktree add --detach "$WT" "$BASE" >/dev/null
ln -s "$MAIN/.venv" "$WT/.venv"
mkdir -p "$WT/tests" "$WT/build"
cp -al "$MAIN/tests/benchmark_schedule" "$WT/tests/benchmark_schedule"
cp "$ROOT/fuse_stub.asm" "$WT/fuse_stub.asm"

run_side() {
  tag=$1
  cd "$WT"
  for a in $ARTIFACTS; do rm -f "tests/benchmark_schedule/$a"; done

  BENCHMARK_PREFIX=nanochat_d24_speedrun_seq512 \
  FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_RACE=1 \
  D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 D24_INRUNTIME_REDUCE=1 D24_LEAN=1 \
    bash build/build_test_d24_runtime_plan_skeleton.sh > "${tag}_build.log" 2>&1

  nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
  nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
  nasm -Iasm/ -f elf64 fuse_stub.asm -o build/fuse_stub.o
  ld build/sys.o build/cuda.o \
     build/test_d24_runtime_plan_skeleton_fusemuon.o build/fuse_stub.o \
     -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/verify_runtime

  BENCHMARK_PREFIX=nanochat_d24_speedrun_seq512 ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
  BENCHMARK_PREFIX=nanochat_d24_speedrun_seq512 ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
  BENCHMARK_PREFIX=nanochat_d24_speedrun_seq512 ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

  start=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES=$DEV ./build/verify_runtime > "${tag}_run.log" 2>&1
  end=$(date +%s.%N)
  echo "$tag elapsed: $(echo "$end - $start" | bc)s"

  for a in $ARTIFACTS; do
    f="tests/benchmark_schedule/$a"
    if [ ! -f "$f" ]; then echo "$tag MISSING $a" >&2; exit 1; fi
    sha256sum "$f" | awk -v a="$a" '{print a" "$1}'
  done > "${tag}_sha.txt"
  echo "--- $tag artifacts ---"; cat "${tag}_sha.txt"
}

echo "=== baseline ($BASE) ==="
run_side baseline

echo "=== applying candidate patch ==="
cd "$WT"
git apply "$ROOT/candidate.patch"
git --no-pager diff --stat | tail -3

echo "=== candidate ==="
run_side candidate

echo "=== compare ==="
if diff -u "$WT/baseline_sha.txt" "$WT/candidate_sha.txt"; then
  echo "SEQ512_VERIFIED: all six artifacts byte-identical"
else
  echo "SEQ512_MISMATCH"; exit 1
fi
echo "worktree: $WT"
