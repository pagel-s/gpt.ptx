#!/bin/bash
# Phase 3 S3 Slice 3a-ii — VERIFY the K-step resident loop against the real staged
# pipeline. The loop's novel claim is that step N's forward correctly trains on the
# params step N-1's optimizers produced. We verify that at N=2 by comparing the
# loop's step-2 reduced gradient to the gradient a real staged step 2 produces:
#
#   loop:   run K=2, capture d24_frontier_reduced (= its step-2 grad)
#   staged: run fused K=1 -> step-1 checkpoints; disk-promote (matrices->source,
#           AdamW->seeds) via apply_nanochat_frontier_step; stage the promoted
#           source+seeds as the base params; rebuild + run the runtime -> its
#           reduced grad == the real step-2 gradient.
#   assert  loop step-2 grad == staged step-2 grad (byte-identical).
#
# This isolates the loop's forward-feedback (promote + resident source + seed
# feedback); the optimizer carry itself is already Phase 1/2-verified (resident ==
# carried sequential steps). Run on maddog (48GB).
set -e

PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
SCHED="tests/benchmark_schedule"
GRAD="$SCHED/d24_frontier_reduced_parameter_grads_f32.bin"
export BENCHMARK_PREFIX="$PREFIX"

SRC="$SCHED/${PREFIX}_frontier_parameter_source_f32.bin"
STREAM="$SCHED/${PREFIX}_frontier_parameter_stream_i64.bin"
LMH="$SCHED/${PREFIX}_lm_head_seed_f32.bin"
RESID="$SCHED/${PREFIX}_resid_lambda_seed_f32.bin"
X0L="$SCHED/${PREFIX}_x0_lambda_seed_f32.bin"
BASE_FILES="$SRC $STREAM $LMH $RESID $X0L"

restore() { for f in $BASE_FILES; do [ -f "$f.kloopbak" ] && mv -f "$f.kloopbak" "$f"; done; }
trap restore EXIT
for f in $BASE_FILES; do cp "$f" "$f.kloopbak"; done   # protect the base params

echo "=== [1/6] K-loop K=2 -> capture its step-2 reduced gradient ==="
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" FUSE_KLOOP=1 FUSE_KLOOP_STEPS=2 FUSE_RESIDENT_STEPS=2 \
  bash build/build_test_d24_fuse_runtime_full.sh 2>&1 | tail -2 || true
cp "$GRAD" "$SCHED/kloop_grad2.bin"
restore; for f in $BASE_FILES; do cp "$f" "$f.kloopbak"; done   # goldens may have touched base; re-protect

echo "=== [2/6] Fused K=1 -> step-1 optimizer checkpoints ==="
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" FUSE_KLOOP=1 FUSE_KLOOP_STEPS=1 FUSE_RESIDENT_STEPS=1 \
  bash build/build_test_d24_fuse_runtime_full.sh 2>&1 | tail -2 || true

echo "=== [3/6] Disk promote (matrices->source, AdamW->seeds) from step-1 checkpoints ==="
./.venv/bin/python tools/apply_nanochat_frontier_step.py \
  --benchmark-prefix "$PREFIX" --suffix step1 --carry-adamw

echo "=== [4/6] Stage the promoted source/stream/seeds as the base params ==="
cp "$SCHED/${PREFIX}_frontier_parameter_source_step1_f32.bin" "$SRC"
cp "$SCHED/${PREFIX}_frontier_parameter_stream_step1_i64.bin" "$STREAM"
cp "$SCHED/${PREFIX}_lm_head_seed_step1_f32.bin" "$LMH"
cp "$SCHED/${PREFIX}_resid_lambda_seed_step1_f32.bin" "$RESID"
cp "$SCHED/${PREFIX}_x0_lambda_seed_step1_f32.bin" "$X0L"

echo "=== [5/6] Rebuild + run the runtime (staged step 2) -> its reduced gradient ==="
D24_SKIP_SCHEDULE_REGEN=1 D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  bash build/build_test_d24_runtime_plan_skeleton.sh 2>&1 | tail -2
cp "$GRAD" "$SCHED/staged_grad2.bin"

echo "=== [6/6] Verify: K-loop step-2 grad == staged step-2 grad ==="
if cmp -s "$SCHED/kloop_grad2.bin" "$SCHED/staged_grad2.bin"; then
  echo "KLOOP VERIFIED: the K-loop step-2 gradient is byte-identical to the real staged step-2 gradient"
else
  echo "KLOOP GRAD MISMATCH:"; cmp "$SCHED/kloop_grad2.bin" "$SCHED/staged_grad2.bin" | head -1
  ./.venv/bin/python - <<PY
import numpy as np
a=np.fromfile("$SCHED/kloop_grad2.bin",np.float32); b=np.fromfile("$SCHED/staged_grad2.bin",np.float32)
d=np.flatnonzero(a!=b)
print("differing floats:",len(d),"of",len(a))
if len(d): print("first diff idx",int(d[0]),"kloop",float(a[d[0]]),"staged",float(b[d[0]]))
PY
  exit 1
fi
