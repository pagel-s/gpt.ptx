#!/bin/bash
# #14 Phase 1 — resident multi-step AdamW.
#
# Proves that holding the full param+first+second optimizer state on the GPU
# across K steps (checkpointed once) is BYTE-IDENTICAL to running K sequential
# file-based steps that each carry the 4.4GB checkpoint through disk. Same
# kernel, same order, same per-step schedule + gradients — the only difference
# is that resident mode skips the per-step checkpoint write+read round-trip.
set -e
K="${K:-3}"
PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
SCHED="tests/benchmark_schedule"
CKPT="${SCHED}/d24_adamw_optimizer_checkpoint_f32.bin"
GOLDEN="${SCHED}/d24_adamw_golden_checkpoint_f32.bin"

# REUSE=1 skips regenerating manifests + the runtime backward gradients on
# step 1 (use when a prior runtime run already produced them — e.g. after a
# WSL2-flaky retry of the runtime stage on its own).
STEP1_REUSE="${REUSE:-0}"

# The Python per-step numerical checker validates AdamW math against a numpy
# reference (needs the real backward gradients); that math is already verified
# elsewhere. This harness proves the RESIDENT path equals the file-based path,
# which is a byte-diff of the two checkpoints — so reference checks are skipped
# here (also lets the harness run on fabricated/deterministic gradients when the
# depth-24 gradient-producing runtime can't run on this card).
echo "=== sequential golden: ${K} carried file-based steps ==="
BENCHMARK_PREFIX="${PREFIX}" D24_REUSE_D24_RUNTIME="${STEP1_REUSE}" \
  D24_SKIP_REFERENCE_CHECKS=1 D24_ADAMW_STEP=1 D24_ADAMW_CARRY_STATE=0 \
  bash build/build_test_d24_adamw_optimizer.sh
for k in $(seq 2 "${K}"); do
  BENCHMARK_PREFIX="${PREFIX}" D24_REUSE_D24_RUNTIME=1 D24_SKIP_REFERENCE_CHECKS=1 \
    D24_ADAMW_STEP="${k}" D24_ADAMW_CARRY_STATE=1 \
    bash build/build_test_d24_adamw_optimizer.sh
done
cp "${CKPT}" "${GOLDEN}"
echo "golden checkpoint saved: ${GOLDEN}"

echo "=== resident: one process, ${K} steps, state resident on the GPU ==="
BENCHMARK_PREFIX="${PREFIX}" D24_REUSE_D24_RUNTIME=1 \
  D24_ADAMW_RESIDENT_STEPS="${K}" bash build/build_test_d24_adamw_optimizer.sh

echo "=== compare ==="
if cmp "${GOLDEN}" "${CKPT}"; then
  echo "PASS: resident ${K}-step checkpoint is BYTE-IDENTICAL to ${K} sequential steps"
else
  echo "FAIL: resident checkpoint differs from sequential" >&2
  exit 1
fi
