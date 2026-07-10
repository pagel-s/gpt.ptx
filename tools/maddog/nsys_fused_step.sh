#!/bin/bash
# Profile the FUSED K-loop binary (not the standalone runtime) and report GPU busy
# vs wall for the whole run.
#
# Why: the standalone step shows an 18.08s kernel span, but the fused loop's
# FUSE_PROFILE marks say its 32 passes alone take ~36s, and the unbiased steady
# step is 45.39s against 16.3s of GPU busy. ~29s/step is not GPU work. Same pass
# code either way, so the difference has to be visible here.
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

PREFIX=${PREFIX:-nanochat_d24_speedrun_seq2048}
DEV=${DEV:-1}
K=${K:-3}
OUT=${OUT:-prof_fused}

export BENCHMARK_PREFIX=$PREFIX
export D24_REUSE_D24_RUNTIME=1 D24_REUSE_D24_GRADIENTS=1
export D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 FUSE_RACE=1

echo "=== building fused K=$K ==="
FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  D24_INRUNTIME_REDUCE=1 D24_LEAN=1 D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh > "${OUT}_rt.log" 2>&1
FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  D24_ADAMW_RESIDENT_STEPS=1 bash build/build_test_d24_adamw_optimizer.sh > "${OUT}_adamw.log" 2>&1
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  MUON_RESIDENT_STEPS=1 bash build/build_test_d24_muon_gate_optimizer.sh > "${OUT}_muon.log" 2>&1

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/nsys_fused

./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

echo "=== nsys profile (K=$K) -> $OUT ==="
rm -f "$OUT.nsys-rep" "$OUT.sqlite"
start=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=$DEV nsys profile --trace=cuda --force-overwrite=true \
  -o "$OUT" ./build/nsys_fused > "${OUT}_run.log" 2>&1
end=$(date +%s.%N)
echo "wall: $(echo "$end - $start" | bc)s"
nsys export --type sqlite --force-overwrite=true -o "$OUT.sqlite" "$OUT.nsys-rep" >/dev/null 2>&1
./.venv/bin/python tools/analyze_fused_trace.py "$OUT.sqlite"
