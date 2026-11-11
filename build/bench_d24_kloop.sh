#!/bin/bash
# Benchmark the fused K-step resident training loop in race trim
# (lean mode + in-runtime reduce; bf16 impossible here: the bounded profile has token_rows=2, wmma needs %16). Builds and times the
# fused binary at K=1 and K=3; marginal per-step time = (t3 - t1) / 2, which
# cancels the one-time init (data load, param upload, optimizer-state init).
# Run on maddog. Note: the loop still emits the ~2.9GB reduced grad to disk each
# step (S1 pwrite path) — included in the measurement, flagged in the report.
set -e
cd "$(dirname "$0")/.."
export BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
# maddog is HETEROGENEOUS: GPUs 0,3,4,5 are RTX 6000 Ada; GPUs 1,2 are RTX A6000
# (Ampere). The whole scoreboard history was measured on device 1. Defaulting to 0
# would silently benchmark different, much faster silicon and compare it to that
# history, so default to 1 and make the choice visible.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
echo "=== device $CUDA_VISIBLE_DEVICES: $(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown) ==="
export D24_REUSE_D24_RUNTIME=1 D24_REUSE_D24_GRADIENTS=1

build_and_time() {
  local K=$1
  echo "=== build K=$K (lean) ==="
  FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
    D24_INRUNTIME_REDUCE=1 D24_LEAN=1 D24_SKIP_REFERENCE_CHECKS=1 \
    bash build/build_test_d24_runtime_plan_skeleton.sh >/dev/null
  FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
    D24_ADAMW_RESIDENT_STEPS=1 bash build/build_test_d24_adamw_optimizer.sh >/dev/null
  FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
    MUON_RESIDENT_STEPS=1 bash build/build_test_d24_muon_gate_optimizer.sh >/dev/null
  nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
  # CUDA_ASM_DEFINES lets the perf run opt into -DD24_SKIP_KERNEL_SYNC (drops the
  # ~1-sync-per-launch overhead; proven bit-exact at base+seq768 locally). Default OFF:
  # this bench has D24_SKIP_REFERENCE_CHECKS=1, so only enable it AFTER the maddog
  # seq512 byte-identity harness confirms the fused path is byte-identical without syncs.
  nasm -Iasm/ -f elf64 asm/cuda.asm ${CUDA_ASM_DEFINES:-} -o build/cuda.o
  ld build/sys.o build/cuda.o \
    build/test_d24_runtime_plan_skeleton_fusemuon.o \
    build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
    -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/bench_kloop_k$K
  ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null
  echo "=== run K=$K ==="
  local t0=$(date +%s.%N)
  ./build/bench_kloop_k$K >/dev/null
  local t1=$(date +%s.%N)
  echo "K=$K wall: $(echo "$t1 - $t0" | bc)s"
}

# (t_K - t_1)/(K-1) is biased LOW by W/(K-1), where W is one-time work carried by
# the K=1 run's single step (it is both the first step and the final step, so it
# pays optimizer-state init AND the checkpoint writeback AND the gradient emit).
# Sweep K to expose the bias: KS="1 3 5".
KS=${KS:-1 3}
for k in $KS; do build_and_time "$k"; done
echo "=== DO NOT use (t_K - t_1)/(K-1): it is biased LOW by W/(K-1). ==="
echo "=== The unbiased steady-state step is (t_K - t_J)/(K - J) for two K >= 2, ==="
echo "=== because both walls share startup, step 1, and the final-step writeback. ==="
echo "=== Measured 2026-07-10: W = 13.0s, consistent from K=3 and K=5. ==="
