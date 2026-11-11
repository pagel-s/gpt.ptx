#!/bin/bash
# Time one full-context (2048-token) RACE runtime step on maddog: forward ->
# backward -> in-runtime reduce, linked against the stub that exits at the
# optimizer handoff. Run from the repo root ON maddog.
#   DEV=1 bash tools/maddog/run_seq2048.sh
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

PREFIX=${PREFIX:-nanochat_d24_speedrun_seq2048}
DEV=${DEV:-1}

ARTIFACTS="d24_frontier_reduced_parameter_grads_f32.bin
d24_frontier_backward_x0_mean_f32.bin
d24_frontier_backward_all_transition_scalars_mean_f32.bin
d24_frontier_backward_all_value_stream_samples_mean_f32.bin
d24_lm_head_weight_grad_mean_f32.bin
d24_train_ce_loss_mean.bin"

# FUSE_MUON_BUILD skips schedule regen, so a brand-new profile needs its plan
# files made once up front.
if [ ! -f "tests/benchmark_schedule/${PREFIX}_frontier_parameter_stream_i64.bin" ]; then
  echo "=== generating $PREFIX schedule ==="
  ./.venv/bin/python tools/gen_benchmark_schedule.py > seq2048_schedule.log 2>&1
fi

echo "=== building $PREFIX RACE runtime ==="
BENCHMARK_PREFIX=$PREFIX \
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_RACE=1 \
D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 D24_INRUNTIME_REDUCE=1 D24_LEAN=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh > seq2048_build.log 2>&1

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tools/maddog/fuse_stub.asm -o build/fuse_stub.o
ld build/sys.o build/cuda.o \
   build/test_d24_runtime_plan_skeleton_fusemuon.o build/fuse_stub.o \
   -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/seq2048_runtime
size build/seq2048_runtime

BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

for a in $ARTIFACTS; do rm -f "tests/benchmark_schedule/$a"; done

echo "=== running one $PREFIX step on device $DEV ==="
start=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=$DEV ./build/seq2048_runtime > seq2048_run.log 2>&1
end=$(date +%s.%N)
step=$(echo "$end - $start" | bc)

for a in $ARTIFACTS; do
  [ -f "tests/benchmark_schedule/$a" ] || { echo "MISSING $a" >&2; exit 1; }
done

echo "SEQ2048 step: ${step}s"
echo "tokens/step = 32 microsteps x 2048 = 65536"
echo "throughput  = $(echo "scale=1; 65536 / $step" | bc) tok/s"
echo "grep FAIL:"; grep -ci fail seq2048_run.log || true
