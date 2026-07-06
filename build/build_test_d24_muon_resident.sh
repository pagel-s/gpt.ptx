#!/bin/bash
# Phase 2 Step 2 -- resident multi-step Muon.
#
# Proves that holding the full param+momentum+factored-second Muon optimizer
# state (~11GB) on the GPU across K steps (checkpointed once) is BYTE-IDENTICAL
# to running K sequential file-carried steps that round-trip the checkpoint
# through disk every step. Same kernels, same per-step schedule, same reused
# gradients -- the only difference is that the state never leaves the GPU
# between steps.
#
# The resident path drives the matrix plan only: every gate_plan row is a
# byte-exact duplicate (offsets, source, dims, group 6) of a gate-shaped
# matrix_plan row, so the file-carried path's matrix loop -- running after the
# gate loop -- already fixes the final checkpoint at those shared offsets. That
# makes matrix-only in place byte-identical to the full two-loop pass while
# avoiding a double in-place update of the gate params.
set -e
K="${K:-2}"
PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
SCHED="tests/benchmark_schedule"
CKPT="${SCHED}/d24_muon_gate_optimizer_checkpoint_f32.bin"
GOLDEN="${SCHED}/d24_muon_resident_golden_checkpoint_f32.bin"

# REUSE=1 (default) reuses the already-generated depth-24 gradients + reduced
# matrix image (skips the heavy runtime+reduction). Set REUSE=0 to regenerate.
REUSE="${D24_REUSE_D24_GRADIENTS:-1}"

echo "=== sequential golden: ${K} carried Muon steps ==="
BENCHMARK_PREFIX="${PREFIX}" D24_REUSE_D24_GRADIENTS="${REUSE}" \
  D24_SKIP_REFERENCE_CHECKS=1 D24_MUON_STEP=1 D24_MUON_CARRY_STATE=0 \
  bash build/build_test_d24_muon_gate_optimizer.sh
for k in $(seq 2 "${K}"); do
  BENCHMARK_PREFIX="${PREFIX}" D24_REUSE_D24_GRADIENTS=1 D24_SKIP_REFERENCE_CHECKS=1 \
    D24_MUON_STEP="${k}" D24_MUON_CARRY_STATE=1 \
    bash build/build_test_d24_muon_gate_optimizer.sh
done
cp "${CKPT}" "${GOLDEN}"
echo "golden checkpoint saved: ${GOLDEN}"

echo "=== resident: one process, ${K} steps resident on the GPU ==="
BENCHMARK_PREFIX="${PREFIX}" D24_REUSE_D24_GRADIENTS=1 D24_SKIP_REFERENCE_CHECKS=1 \
  MUON_RESIDENT_STEPS="${K}" D24_MUON_STEP=1 D24_MUON_CARRY_STATE=0 \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== compare ==="
if cmp "${GOLDEN}" "${CKPT}"; then
  echo "PASS: resident ${K}-step Muon checkpoint is BYTE-IDENTICAL to ${K} sequential steps"
else
  echo "FAIL: resident checkpoint differs from sequential" >&2
  exit 1
fi
