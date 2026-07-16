#!/bin/bash
ulimit -n 1048576 2>/dev/null || true   # full-sweep (512+ microsteps) needs many fds
# Phase-4 directional evidence: run the fused d24 K-step OUTER training loop
# (forward reads resident source -> bwd -> reduce -> AdamW -> Muon -> promote
# updates the resident source -> next step trains on updated params) and print
# the per-step train CE. If it descends, the hand-written d24 training loop
# genuinely converges (not just byte-exact for one step).
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
cd /mnt/STORAGE7/sebastian/minimalgpt_tc

PREFIX=${PREFIX:-nanochat_d24_speedrun_seq512}
DEV=${DEV:-1}
K=${K:-10}
export BENCHMARK_PREFIX=$PREFIX
export D24_REUSE_D24_RUNTIME=1 D24_REUSE_D24_GRADIENTS=1
export D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 FUSE_RACE=1

echo "=== [1/4] build fused runtime (FUSE_KLOOP K=$K, loss trace ON) ==="
FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  FUSE_KLOOP_LOSS_TRACE=1 \
  D24_INRUNTIME_REDUCE=1 D24_LEAN=1 D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh > p4_rt.log 2>&1
echo "    runtime built"

echo "=== [2/4] build chained AdamW (1 resident step / outer iter) ==="
FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  D24_ADAMW_RESIDENT_STEPS=1 \
  bash build/build_test_d24_adamw_optimizer.sh > p4_adamw.log 2>&1
echo "    adamw built"

echo "=== [3/4] build fused Muon (1 resident step / outer iter) ==="
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  MUON_RESIDENT_STEPS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh > p4_muon.log 2>&1
echo "    muon built"

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/p4_converge

./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

echo "=== [4/4] run K=$K outer training steps (dev $DEV) ==="
start=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=$DEV ./build/p4_converge > p4_run.log 2>&1 || echo "RUN EXIT=$?"
end=$(date +%s.%N)
echo "wall: $(echo "$end - $start" | bc)s"
echo "=== per-step CE trace (KLOOP_STEP_CE_x1e6; divide by 1e6) ==="
grep -a "KLOOP_STEP_CE_x1e6" p4_run.log || echo "(no trace lines -- tail of run log:)"
grep -a "KLOOP_STEP_CE_x1e6" p4_run.log || tail -25 p4_run.log
