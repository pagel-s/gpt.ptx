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

# the resident path's authoritative output is the single final checkpoint (this
# is exactly what the resident-vs-sequential harnesses byte-diff).
ADAMW_CKPT="$SCHED/d24_adamw_optimizer_checkpoint_f32.bin"
MUON_CKPT="$SCHED/d24_muon_gate_optimizer_checkpoint_f32.bin"

echo "=== [4/5] Running combined binary + stashing both checkpoints ==="
rm -f "$ADAMW_CKPT" "$MUON_CKPT"
./build/test_d24_combined_optimizer
for c in "$ADAMW_CKPT" "$MUON_CKPT"; do
  if [ ! -f "$c" ]; then echo "combined binary did not write $c — aborting" >&2; exit 1; fi
done
cp "$ADAMW_CKPT" "$SCHED/d24_adamw_combined_checkpoint_f32.bin"
cp "$MUON_CKPT"  "$SCHED/d24_muon_combined_checkpoint_f32.bin"
echo "stashed combined AdamW + Muon checkpoints"

echo "=== [5/5] Rebuilding standalone resident goldens (K=${K}) ==="
D24_SKIP_REFERENCE_CHECKS=1 D24_ADAMW_RESIDENT_STEPS="${K}" bash build/build_test_d24_adamw_optimizer.sh
D24_SKIP_REFERENCE_CHECKS=1 MUON_RESIDENT_STEPS="${K}"      bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== Verifying combined == standalone resident (byte-identical) ==="
fail=0
if cmp -s "$SCHED/d24_adamw_combined_checkpoint_f32.bin" "$ADAMW_CKPT"; then
  echo "OK   AdamW checkpoint (combined == standalone resident)"
else
  echo "FAIL AdamW checkpoint differs"; fail=1
fi
if cmp -s "$SCHED/d24_muon_combined_checkpoint_f32.bin" "$MUON_CKPT"; then
  echo "OK   Muon checkpoint (combined == standalone resident)"
else
  echo "FAIL Muon checkpoint differs"; fail=1
fi
if [ "${fail}" -eq 0 ]; then
  echo "COMBINED OPTIMIZER VERIFIED (K=${K}): both phases byte-identical to standalone resident runs"
else
  echo "COMBINED OPTIMIZER MISMATCH"; exit 1
fi
