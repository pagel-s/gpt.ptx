#!/bin/bash
# Phase 3 S3 Slice 3a-ii — VERIFY the K-step resident loop against the real staged
# pipeline. The loop's novel claim: step N's forward trains on the params step N-1's
# optimizers produced. Verify at N=2 by comparing the loop's step-2 reduced gradient
# to the gradient a real staged step 2 produces.
#
#   loop:   run K=2, capture d24_frontier_reduced (= its step-2 grad)
#   staged: run fused K=1 -> step-1 checkpoints; disk-promote (matrices->source,
#           AdamW->carried seeds) via apply_nanochat_frontier_step --suffix step1;
#           run the STANDALONE runtime with D24_FRONTIER_SOURCE_SUFFIX=step1 (the
#           runtime manifest loads the promoted source+stream+carried seeds at
#           startup) -> its reduced grad == the real step-2 gradient.
#   assert  loop step-2 grad == staged step-2 grad (byte-identical).
#
# This isolates the loop's forward feedback (on-device promote + resident source +
# AdamW seed feedback) against an INDEPENDENT code path (the normal disk-fed
# forward); the optimizer carry itself is already Phase 1/2-verified. The standalone
# forward (pread) and the FUSE_KLOOP forward (dtod) are proven equivalent (3a), so a
# match means the loop's on-device promote+feedback == the disk promote. maddog only.
set -e

PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
SCHED="tests/benchmark_schedule"
GRAD="$SCHED/d24_frontier_reduced_parameter_grads_f32.bin"
export BENCHMARK_PREFIX="$PREFIX"
CVD="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== [1/6] K-loop K=2 -> capture its step-2 reduced gradient ==="
CUDA_VISIBLE_DEVICES="$CVD" FUSE_KLOOP=1 FUSE_KLOOP_STEPS=2 FUSE_RESIDENT_STEPS=2 \
  bash build/build_test_d24_fuse_runtime_full.sh 2>&1 | tail -2 || true
cp "$GRAD" "$SCHED/kloop_grad2.bin"

echo "=== [2/6] Fused K=1 -> step-1 optimizer checkpoints ==="
CUDA_VISIBLE_DEVICES="$CVD" FUSE_KLOOP=1 FUSE_KLOOP_STEPS=1 FUSE_RESIDENT_STEPS=1 \
  bash build/build_test_d24_fuse_runtime_full.sh 2>&1 | tail -2 || true

echo "=== [3/6] Disk promote from step-1 checkpoints (--carry-adamw --suffix step1) ==="
./.venv/bin/python tools/apply_nanochat_frontier_step.py \
  --benchmark-prefix "$PREFIX" --suffix step1 --carry-adamw

echo "=== [4/6] Ensure a standalone in-runtime-reduce runtime binary exists ==="
D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 CUDA_VISIBLE_DEVICES="$CVD" \
  bash build/build_test_d24_runtime_plan_skeleton.sh 2>&1 | tail -2

echo "=== [5/6] Staged step 2: reuse the runtime with the promoted suffix (manifest-driven) ==="
D24_FRONTIER_SOURCE_SUFFIX=step1 D24_RUNTIME_PLAN_REUSE_BUILD=1 D24_INRUNTIME_REDUCE=1 \
  D24_SKIP_REFERENCE_CHECKS=1 CUDA_VISIBLE_DEVICES="$CVD" \
  bash build/build_test_d24_runtime_plan_skeleton.sh 2>&1 | tail -2
cp "$GRAD" "$SCHED/staged_grad2.bin"

echo "=== [6/6] Verify: K-loop step-2 grad == staged step-2 grad ==="
if cmp -s "$SCHED/kloop_grad2.bin" "$SCHED/staged_grad2.bin"; then
  echo "KLOOP VERIFIED: the K-loop step-2 gradient is byte-identical to the real staged step-2 gradient"
else
  echo "KLOOP GRAD MISMATCH:"
  ./.venv/bin/python - <<PY
import numpy as np
a=np.fromfile("$SCHED/kloop_grad2.bin",np.float32); b=np.fromfile("$SCHED/staged_grad2.bin",np.float32)
n=min(a.size,b.size); a,b=a[:n],b[:n]; d=np.flatnonzero(a!=b)
print("differing floats:",len(d),"of",n,f"({100*len(d)/max(n,1):.2f}%)  max_abs_diff:",float(np.max(np.abs(a-b))) if n else 0)
if len(d): i=int(d[0]); print("first diff float",i,"byte",i*4,"kloop",float(a[i]),"staged",float(b[i]))
PY
  exit 1
fi
