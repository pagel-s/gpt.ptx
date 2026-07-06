#!/bin/bash
# Phase 3 S3 Slice 3b-i — verify the on-device AdamW gradient assembly.
# Under -DFUSE_ADAMW the resident AdamW assembles the reduced gradient into a
# resident device buffer during its source loop and reads each chunk's grad slice
# device-to-device in the K-step resident loop (no d24_adamw_reduced disk
# round-trip). We assert its checkpoint is byte-identical to the standalone
# resident AdamW (which reads that gradient from disk) — and the standalone
# resident path is already proven == K sequential file-carried steps
# (build_test_d24_adamw_resident.sh), so this is transitively == the file pipeline.
#
# Run on maddog (48GB). Assumes the speedrun schedule + AdamW gradients exist.
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
K="${FUSE_RESIDENT_STEPS:-2}"
SCHED="tests/benchmark_schedule"
CKPT="$SCHED/d24_adamw_optimizer_checkpoint_f32.bin"
export D24_REUSE_D24_RUNTIME="${D24_REUSE_D24_RUNTIME:-1}"
export BENCHMARK_PREFIX

echo "=== [1/3] Standalone resident AdamW golden (K=${K}, grad from disk) ==="
D24_SKIP_REFERENCE_CHECKS=1 D24_ADAMW_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_adamw_optimizer.sh
if [ ! -f "$CKPT" ]; then echo "standalone resident did not write $CKPT" >&2; exit 1; fi
cp "$CKPT" "$SCHED/d24_adamw_golden_resident_checkpoint_f32.bin"

echo "=== [2/3] FUSE_ADAMW resident (K=${K}, grad assembled+read on-device) ==="
rm -f "$CKPT"
FUSE_ADAMW=1 D24_SKIP_REFERENCE_CHECKS=1 D24_ADAMW_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_adamw_optimizer.sh
if [ ! -f "$CKPT" ]; then echo "FUSE_ADAMW resident did not write $CKPT" >&2; exit 1; fi

echo "=== [3/3] Verifying FUSE_ADAMW == standalone resident (byte-identical) ==="
if cmp -s "$SCHED/d24_adamw_golden_resident_checkpoint_f32.bin" "$CKPT"; then
  echo "FUSE ADAMW VERIFIED (K=${K}): on-device gradient assembly byte-identical to disk-fed resident AdamW"
else
  echo "FUSE ADAMW MISMATCH: on-device grad checkpoint differs from disk-fed resident"; exit 1
fi
