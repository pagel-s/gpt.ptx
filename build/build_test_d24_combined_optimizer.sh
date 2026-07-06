#!/bin/bash
# Phase 3 S2 — combined resident optimizer: ONE process/binary that runs the
# resident AdamW phase then the resident Muon phase (AdamW destroys its CUDA
# context before jumping to the Muon entry, so peak GPU use is max(phase), not
# sum). Both phases reuse the standalone resident code paths verbatim, gated by
# -DCOMBINED_OPTIMIZER (see the two sibling build scripts). This harness links
# the two .o files, runs the combined binary, then rebuilds+runs the standalone
# resident optimizers as goldens and asserts every GPU output is byte-identical.
#
# Verify-only harness: assumes the speedrun schedule + gradients already exist
# (default reuse=1). Run on maddog (48GB) — 16GB WSL2 can't hold the ~11GB Muon
# resident state.
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
K="${COMBINED_RESIDENT_STEPS:-2}"
SCHED="tests/benchmark_schedule"
export D24_REUSE_D24_RUNTIME="${D24_REUSE_D24_RUNTIME:-1}"
export D24_REUSE_D24_GRADIENTS="${D24_REUSE_D24_GRADIENTS:-1}"
export BENCHMARK_PREFIX

echo "=== [1/5] Building AdamW .o (COMBINED_OPTIMIZER, resident K=${K}) ==="
COMBINED_OPTIMIZER_BUILD=1 D24_ADAMW_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_adamw_optimizer.sh

echo "=== [2/5] Building Muon .o (COMBINED_OPTIMIZER, resident K=${K}) ==="
COMBINED_OPTIMIZER_BUILD=1 MUON_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== [3/5] Linking combined binary (AdamW entry _start -> muon_optimizer_entry) ==="
ld build/sys.o build/cuda.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 \
  -o build/test_d24_combined_optimizer

echo "=== [4/5] Running combined binary + stashing its GPU outputs ==="
rm -f $SCHED/d24_adamw_*_gpu_f32.bin $SCHED/d24_muon_*_gpu_f32.bin
./build/test_d24_combined_optimizer
STASH="$SCHED/_combined_stash"
rm -rf "$STASH"; mkdir -p "$STASH"
cp $SCHED/d24_adamw_*_gpu_f32.bin $SCHED/d24_muon_*_gpu_f32.bin "$STASH/" 2>/dev/null || true
stashed=$(ls "$STASH" | wc -l)
if [ "${stashed}" -eq 0 ]; then
  echo "combined binary produced no GPU outputs — aborting" >&2
  exit 1
fi
echo "stashed ${stashed} combined GPU output files"

echo "=== [5/5] Rebuilding standalone resident goldens (K=${K}) ==="
D24_ADAMW_RESIDENT_STEPS="${K}" bash build/build_test_d24_adamw_optimizer.sh
MUON_RESIDENT_STEPS="${K}"      bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== Verifying combined == standalone resident (byte-identical) ==="
fail=0
for f in "$STASH"/*.bin; do
  base=$(basename "$f")
  if [ ! -f "$SCHED/$base" ]; then
    echo "FAIL $base — standalone golden missing"; fail=1; continue
  fi
  if cmp -s "$f" "$SCHED/$base"; then
    echo "OK   $base"
  else
    echo "FAIL $base — combined differs from standalone resident"; fail=1
  fi
done
if [ "${fail}" -eq 0 ]; then
  echo "COMBINED OPTIMIZER VERIFIED (K=${K}): both phases byte-identical to standalone resident runs"
else
  echo "COMBINED OPTIMIZER MISMATCH"; exit 1
fi
