#!/bin/bash
# Clean 2-GPU DP step decomposition via FUSE_PROFILE phase marks (no D24_REUSE, so the
# gradient is REAL/correct). The wall-marginal method is confounded (REUSE breaks the DP
# gradient; no-REUSE startup regen masks the step) -- phase marks isolate the per-step
# passes / all-reduce ('R') / optimizer directly, immune to the one-time startup cost.
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/mnt/STORAGE7/sebastian; PREFIX=nanochat_d24_speedrun_seq2048
GPUS=${GPUS:-0,4}; WORLD=${WORLD:-2}; SLOT=2919242496; KVAL=${KVAL:-2}   # WORLD=1 => single-GPU baseline
cd "$ROOT/minimalgpt_tc" || exit 1
SCHED=tests/benchmark_schedule
PLAN=$SCHED/${PREFIX}_microbatch_plan_i64.bin
SHM=/dev/shm/dp_allreduce_shm.bin
export BENCHMARK_PREFIX=$PREFIX D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 FUSE_RACE=1 FUSE_PROFILE=1
[ -f "$ROOT/dpg_plan_base.bin" ] || { echo "need dpg_plan_base.bin"; exit 1; }

FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$KVAL D24_ADAMW_RESIDENT_STEPS=${RESID:-$KVAL} \
  bash build/build_test_d24_adamw_optimizer.sh > "$ROOT/dpp_ad.log" 2>&1
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$KVAL MUON_RESIDENT_STEPS=${RESID:-$KVAL} \
  bash build/build_test_d24_muon_gate_optimizer.sh > "$ROOT/dpp_mu.log" 2>&1
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm ${CUDA_ASM_DEFINES:-} -o build/cuda.o
build_rank () {
  ./.venv/bin/python tools/dp_mask_microbatch_plan.py "$ROOT/dpg_plan_base.bin" "$PLAN" --rank "$1" --dp-world $WORLD
  FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$KVAL \
    D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 D24_DP_WORLD=$WORLD D24_DP_RANK="$1" D24_DP_RING="${D24_DP_RING:-}" \
    bash build/build_test_d24_runtime_plan_skeleton.sh > "$ROOT/dpp_rt$1.log" 2>&1
  ld build/sys.o build/cuda.o build/test_d24_runtime_plan_skeleton_fusemuon.o \
     build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
     -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "build/dp_rank$1"
  ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null
}
echo "=== build ranks (FUSE_PROFILE, no REUSE, K=$KVAL, WORLD=$WORLD) ==="
for r in $(seq 0 $((WORLD-1))); do build_rank "$r"; done
cp "$ROOT/dpg_plan_base.bin" "$PLAN"
rm -f "$SHM" /dev/shm/dp_host_allreduce_shm.bin; truncate -s $((128 + WORLD*64)) "$SHM"; truncate -s $((4096 + WORLD*268435456)) /dev/shm/dp_host_allreduce_shm.bin
IFS=',' read -ra G <<< "$GPUS"
echo "=== run 2-GPU DP (GPUs $GPUS, K=$KVAL) ==="
pids=()
for r in $(seq 0 $((WORLD-1))); do
  CUDA_VISIBLE_DEVICES=$GPUS ./build/dp_rank$r > "$ROOT/dpp_run$r.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "=== rank0 phase marks (Pb=pass end, R=all-reduce, PF=fwd/bwd/reduce+AR, PA=AdamW, PM=Muon) ==="
grep -aoE "^P[A-Za-z] [0-9]+" "$ROOT/dpp_run0.log" | awk '{printf "%s %.3fs\n",$1,$2/1e9}' | tail -60
echo "=== pass count per step (Pb) ==="; grep -ac '^Pb ' "$ROOT/dpp_run0.log"
echo "=== PZ (all-reduce) vs PR (grad-reload) marks ==="; grep -aoE "^P[ZR] [0-9]+" "$ROOT/dpp_run0.log" | awk '{printf "%.3fs\n",$2/1e9}'
echo "=== DPP_DONE ==="
