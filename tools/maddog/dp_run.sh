#!/bin/bash
# 2-GPU in-process data-parallel step via the hand-written in-runtime all-reduce.
# Build per-rank binaries (masked plan + -DD24_DP_RANK/WORLD), launch both on 2 GPUs
# in PARALLEL, and verify the in-process all-reduced d_reduced == the single-GPU golden.
# Reuses dpg_plan_base.bin + dpg_golden.bin from tools/maddog/dp_gate.sh.
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/mnt/STORAGE7/sebastian; PREFIX=nanochat_d24_speedrun_seq2048
GPUS=${GPUS:-2,4}; WORLD=${WORLD:-2}; SLOT=2919242496; KVAL=${KVAL:-1}   # WORLD=N processes (P2P-connected GPUs)
cd "$ROOT/minimalgpt_tc" || exit 1
SCHED=tests/benchmark_schedule
PLAN=$SCHED/${PREFIX}_microbatch_plan_i64.bin
EMIT=$SCHED/d24_frontier_reduced_parameter_grads_f32.bin
SHM=/dev/shm/dp_allreduce_shm.bin
export BENCHMARK_PREFIX=$PREFIX D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 FUSE_RACE=1
# NO D24_REUSE (it breaks the DP gradient); correctness gate needs the fresh backward
[ -f "$ROOT/dpg_plan_base.bin" ] && [ -f "$ROOT/dpg_golden.bin" ] || { echo "need dpg_plan_base.bin + dpg_golden.bin (run dp_gate.sh first)"; exit 1; }

# adamw + muon are DP-agnostic: build once
FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$KVAL D24_ADAMW_RESIDENT_STEPS=1 \
  bash build/build_test_d24_adamw_optimizer.sh > "$ROOT/dpar_ad.log" 2>&1
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$KVAL MUON_RESIDENT_STEPS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh > "$ROOT/dpar_mu.log" 2>&1
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o

build_rank () {  # $1 = rank : mask plan, build world=2 runtime, link per-rank binary
  ./.venv/bin/python tools/dp_mask_microbatch_plan.py "$ROOT/dpg_plan_base.bin" "$PLAN" --rank "$1" --dp-world $WORLD
  FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$KVAL \
    D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 \
    D24_DP_WORLD=$WORLD D24_DP_RANK="$1" D24_DP_RING="${D24_DP_RING:-}" \
    D24_DP_ADAMW_ALLREDUCE="${D24_DP_ADAMW_ALLREDUCE:-}" D24_DP_TRACE="${D24_DP_TRACE:-}" \
    bash build/build_test_d24_runtime_plan_skeleton.sh > "$ROOT/dpar_rt$1.log" 2>&1
  grep -aoE "MICRO_SMOKE_ROW=[0-9]+" "$ROOT/dpar_rt$1.log" | tail -1
  ld build/sys.o build/cuda.o build/test_d24_runtime_plan_skeleton_fusemuon.o \
     build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
     -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "build/dp_rank$1"
  ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null
}
for r in $(seq 0 $((WORLD-1))); do echo "=== build rank $r/$WORLD ==="; build_rank "$r"; done
cp "$ROOT/dpg_plan_base.bin" "$PLAN"       # restore base plan

rm -f "$SHM" /dev/shm/dp_host_allreduce_shm.bin; truncate -s $((128 + WORLD*64)) "$SHM"; truncate -s $((4096 + WORLD*268435456)) /dev/shm/dp_host_allreduce_shm.bin   # barrier zero-init
rm -f "$EMIT"
IFS=',' read -ra G <<< "$GPUS"
echo "=== launch ${WORLD}-GPU DP in parallel (GPUs $GPUS, K=$KVAL) ==="
s0=$(date +%s.%N)
pids=()
for r in $(seq 0 $((WORLD-1))); do
  CUDA_VISIBLE_DEVICES=$GPUS ./build/dp_rank$r > "$ROOT/dpar_run$r.log" 2>&1 &
  pids+=($!)
done
R0=0; for r in $(seq 0 $((WORLD-1))); do wait ${pids[$r]}; rc=$?; [ "$r" = 0 ] && R0=$rc; echo "rank$r rc=$rc"; done
R1=$R0
s1=$(date +%s.%N)
echo "2-GPU wall (K=$KVAL): $(echo "$s1 - $s0" | bc)s  (single-GPU: A6000 K5=738 K1=314 106/step; Ada K5=595.6 K1=202.7 98.2/step)"
echo "--- run tails ---"; tail -3 "$ROOT/dpar_run0.log"; tail -3 "$ROOT/dpar_run1.log"
echo "=== GATE: in-process all-reduced d_reduced vs single-GPU golden ==="
if [ -f "$EMIT" ]; then
  ./.venv/bin/python - "$ROOT/dpg_golden.bin" "$EMIT" <<'PY'
import sys, numpy as np
g=np.fromfile(sys.argv[1],dtype=np.float32); s=np.fromfile(sys.argv[2],dtype=np.float32)
print("sizes:", g.size, s.size)
rel=np.linalg.norm(s-g)/max(np.linalg.norm(g),1e-12)
print(f"L2(dp-golden)/L2(golden)={rel:.3e}  max_abs={np.max(np.abs(s-g)):.3e}")
print("IN-PROCESS ALL-REDUCE GATE:", "PASS" if rel<1e-4 else "FAIL")
PY
else echo "NO EMIT -> inspect dpar_run logs"; fi
echo "=== DPAR_DONE ==="
