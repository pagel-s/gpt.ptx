#!/bin/bash
# Print the first float of AdamW's reloaded x0 mean gradient at every K-loop step.
#
# Chunk 0 of the AdamW plan is sourced from BACKWARD_X0 (3072 real values), and its
# checkpoint says the K-loop's step-1 update consumed g = 1.121762 where a clean
# K=1 run's assembled gradient is 0.04293037. This shows whether reload_fresh_grad
# already sees the wrong value at step 1 (stale/incorrectly-written mean file) or
# whether the corruption happens downstream in the assembly.
#
#   0.04293037 -> u32 1026545601      (correct step-1 x0 mean)
#   1.121762   -> u32 1066374630      (what the K-loop's step-1 update implies)
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

K="${K:-2}"
export BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
export D24_REUSE_D24_RUNTIME=1 D24_REUSE_D24_GRADIENTS=1 FUSE_PROFILE=1
CVD="${CUDA_VISIBLE_DEVICES:-1}"

echo "=== building fused K=$K with the x0 probe ==="
FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS="$K" \
  D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh > probe_x0_rt.log 2>&1
FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS="$K" \
  D24_ADAMW_RESIDENT_STEPS=1 \
  bash build/build_test_d24_adamw_optimizer.sh > probe_x0_adamw.log 2>&1
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS="$K" \
  MUON_RESIDENT_STEPS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh > probe_x0_muon.log 2>&1

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/probe_x0

./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

echo "=== running K=$K ==="
CUDA_VISIBLE_DEVICES="$CVD" ./build/probe_x0 > probe_x0_out.log 2>&1 || true

echo "=== per-step: GX0BITS = reloaded x0 mean[0]; UPDGRAD = what the update consumes ==="
grep -aA1 "^GX0STEP" probe_x0_out.log | paste - - - | sed 's/--//' || true
grep -aE "^GX0STEP|^GX0BITS|^UPDGRAD|^M_AT_ENTRY|^[0-9]+$" probe_x0_out.log | head -20
echo
echo "  1026545601 = 0.04293037 (correct step-1 x0 mean)"
echo "  1066374630 = 1.121762   (correct step-2 x0 mean)"
echo "  M_AT_ENTRY: 0 = zero | 1007463574 = 0.2*g1 (step-1 result) | 1046854825 = 0.2*g2"
echo
echo "=== what the x0 mean FILE holds after the run ==="
./.venv/bin/python - <<'PY'
import numpy as np
a = np.fromfile("tests/benchmark_schedule/d24_frontier_backward_x0_mean_f32.bin", dtype=np.float32, count=4)
print("  d24_frontier_backward_x0_mean_f32.bin[0:4] =", a)
PY
