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
# Stages 7-8 then compare the loop's step-2 AdamW CHECKPOINT to a real carried
# staged step 2. That is NOT redundant with the gradient check: at step 1 both
# paths start from m = v = 0, so step 1's update matches and step 2's *gradient* is
# byte-identical even when the optimizer's moments are wrong. The gradient check is
# structurally blind to the optimizer's own state, and a moment-carry bug lived in
# that blind spot until 2026-07-09 (commit 9946403) -- precisely because the comment
# here used to claim "the optimizer carry itself is already Phase 1/2-verified".
# Phase 1/2 verified the STANDALONE resident optimizer, not the re-entered fused
# entry, which re-ran its init (and zeroed first/second) on every outer step.
#
# The standalone forward (pread) and the FUSE_KLOOP forward (dtod) are proven
# equivalent (3a), so a gradient match means the loop's on-device promote+feedback
# == the disk promote. maddog only.
set -e

PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
SCHED="tests/benchmark_schedule"
GRAD="$SCHED/d24_frontier_reduced_parameter_grads_f32.bin"
export BENCHMARK_PREFIX="$PREFIX"
CVD="${CUDA_VISIBLE_DEVICES:-0}"
STAMP="$(mktemp)"

# The two `|| true` stages below are load-bearing: build_test_d24_fuse_runtime_full.sh
# ends by comparing its checkpoints to standalone-resident goldens computed on a
# FIXED gradient, which a K>=2 K-loop (fresh gradient per step) cannot match. So a
# nonzero exit there is expected. But `|| true` also swallows a real crash, and the
# artifacts it should have produced are prefix-independent d24_* files that a
# previous run may have left behind -- the docs' known false-MISMATCH mode. Assert
# freshness instead of trusting the exit code.
require_fresh() {
  local f="$1" what="$2"
  [ -f "$f" ] || { echo "FATAL: $what did not produce $f" >&2; exit 1; }
  [ "$f" -nt "$STAMP" ] || { echo "FATAL: $what left a STALE $f (older than the stage) -- its run failed" >&2; exit 1; }
}

# The four AdamW mean gradients. No harness has ever compared these between the
# K-loop and the staged pipeline -- only the frontier reduced gradient. They are
# what AdamW actually consumes, so a difference here explains a checkpoint diff.
MEANS="d24_frontier_backward_x0_mean_f32.bin
d24_frontier_backward_all_transition_scalars_mean_f32.bin
d24_frontier_backward_all_value_stream_samples_mean_f32.bin
d24_lm_head_weight_grad_mean_f32.bin"

# What AdamW ACTUALLY consumes: the assembled reduced gradient, in AdamW's own
# chunk layout. It is built by DIFFERENT code on the two paths (K-loop: on-device
# d_adamw_grad via dtod; staged: host loops + HtoD + pwrite), and no harness has
# ever compared it. The four means (stage 5b) are only its *sources*.
AGRAD="$SCHED/d24_adamw_reduced_parameter_grads_f32.bin"
ACKPT="$SCHED/d24_adamw_optimizer_checkpoint_f32.bin"
# build_test_d24_fuse_runtime_full.sh runs the FUSED binary, stashes its checkpoint
# here, and THEN runs a standalone resident K-step golden that OVERWRITES $ACKPT.
# The standalone golden applies the same fixed gradient K times, so at K=2 its
# moments are 0.36*g2 rather than the K-loop's 0.16*g1 + 0.2*g2. Always read the
# fused K-loop's checkpoint from the stash, never from $ACKPT.
AFUSED="$SCHED/d24_adamw_fusedfull_checkpoint_f32.bin"
ANEXT="$SCHED/d24_adamw_optimizer_checkpoint_next_f32.bin"

echo "=== [1/8] K-loop K=2 -> capture its step-2 reduced gradient + AdamW checkpoint ==="
touch "$STAMP"
CUDA_VISIBLE_DEVICES="$CVD" FUSE_KLOOP=1 FUSE_KLOOP_STEPS=2 FUSE_RESIDENT_STEPS=2 \
  bash build/build_test_d24_fuse_runtime_full.sh 2>&1 | tail -6 || true
require_fresh "$GRAD" "K-loop K=2"
require_fresh "$AFUSED" "K-loop K=2"
cp "$GRAD" "$SCHED/kloop_grad2.bin"
cp "$AFUSED" "$SCHED/kloop_adamw_ckpt2.bin"
for m in $MEANS; do require_fresh "$SCHED/$m" "K-loop K=2"; cp "$SCHED/$m" "$SCHED/kloop_$m"; done
require_fresh "$AGRAD" "K-loop K=2"
cp "$AGRAD" "$SCHED/kloop_adamw_grad2.bin"

echo "=== [2/8] Fused K=1 -> step-1 optimizer checkpoints ==="
touch "$STAMP"
CUDA_VISIBLE_DEVICES="$CVD" FUSE_KLOOP=1 FUSE_KLOOP_STEPS=1 FUSE_RESIDENT_STEPS=1 \
  bash build/build_test_d24_fuse_runtime_full.sh 2>&1 | tail -6 || true
require_fresh "$AFUSED" "fused K=1"
# Same trap: $ACKPT now holds stage 2's standalone golden. ckpt_1 must be the
# FUSED K=1 checkpoint, which is what the K-loop's step 1 actually produced.
cp "$AFUSED" "$ACKPT"

echo "=== [3/8] Disk promote from step-1 checkpoints (--carry-adamw --suffix step1) ==="
./.venv/bin/python tools/apply_nanochat_frontier_step.py \
  --benchmark-prefix "$PREFIX" --suffix step1 --carry-adamw

echo "=== [4/8] Ensure a standalone in-runtime-reduce runtime binary exists ==="
D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 CUDA_VISIBLE_DEVICES="$CVD" \
  bash build/build_test_d24_runtime_plan_skeleton.sh 2>&1 | tail -2

echo "=== [5/8] Staged step 2: reuse the runtime with the promoted suffix (manifest-driven) ==="
touch "$STAMP"
D24_FRONTIER_SOURCE_SUFFIX=step1 D24_RUNTIME_PLAN_REUSE_BUILD=1 D24_INRUNTIME_REDUCE=1 \
  D24_SKIP_REFERENCE_CHECKS=1 CUDA_VISIBLE_DEVICES="$CVD" \
  bash build/build_test_d24_runtime_plan_skeleton.sh 2>&1 | tail -2
require_fresh "$GRAD" "staged step 2"
cp "$GRAD" "$SCHED/staged_grad2.bin"
for m in $MEANS; do require_fresh "$SCHED/$m" "staged step 2"; done

echo "=== [5b] Compare the four AdamW mean gradients (K-loop vs staged step 2) ==="
mean_fail=0
for m in $MEANS; do
  if cmp -s "$SCHED/kloop_$m" "$SCHED/$m"; then
    echo "  OK   $m"
  else
    echo "  DIFF $m  ($(cmp "$SCHED/kloop_$m" "$SCHED/$m" 2>&1 | head -1))"
    mean_fail=1
  fi
done
if [ "$mean_fail" = "1" ]; then
  echo "ADAMW MEAN GRADIENTS DIFFER: AdamW's inputs are not the same on the two paths."
  echo "That alone explains a stage-8 checkpoint mismatch; fix this before blaming the optimizer."
fi

echo "=== [6/8] Verify: K-loop step-2 grad == staged step-2 grad ==="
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

echo "=== [7/8] Staged step 2 AdamW: carry ckpt_1, schedule step 2, step-2 grads ==="
# [2] left ckpt_1 at $ACKPT; [5] left the four fresh step-2 mean gradients.
# Carrying reads $ACKPT (params AND moments), writes $ANEXT, then the build script
# PROMOTES it: `mv $ANEXT $ACKPT`. So the staged step-2 checkpoint ends up at
# $ACKPT, not $ANEXT.
# The build script PROMOTES its output over $ACKPT with `mv`, destroying ckpt_1.
# Keep a copy: the stage-8 forensics need step-1's params AND moments to
# reconstruct either path's step-2 update.
cp "$ACKPT" "$SCHED/staged_adamw_ckpt1.bin"
touch "$STAMP"
D24_ADAMW_CARRY_STATE=1 D24_ADAMW_STEP=2 D24_REUSE_D24_RUNTIME=1 \
  D24_SKIP_REFERENCE_CHECKS=1 CUDA_VISIBLE_DEVICES="$CVD" \
  bash build/build_test_d24_adamw_optimizer.sh 2>&1 | tail -3
require_fresh "$ACKPT" "staged carried step-2 AdamW"
require_fresh "$AGRAD" "staged carried step-2 AdamW"
STAGED_CKPT2="$ACKPT"

echo "=== [7b] Compare AdamW's ASSEMBLED reduced gradient (K-loop vs staged) ==="
if cmp -s "$SCHED/kloop_adamw_grad2.bin" "$AGRAD"; then
  echo "  OK   d24_adamw_reduced_parameter_grads_f32.bin"
else
  echo "  DIFF $(cmp "$SCHED/kloop_adamw_grad2.bin" "$AGRAD" 2>&1 | head -1)"
  echo "ADAMW ASSEMBLED GRADIENT DIFFERS: the optimizer's real input is not the same"
  echo "on the two paths, even though its four mean SOURCES are (stage 5b). The bug is"
  echo "in the gradient assembly (.chunk_source_loop), not in the update."
fi

echo "=== [8/8] Verify: K-loop step-2 AdamW checkpoint == staged carried step-2 ==="
if cmp -s "$SCHED/kloop_adamw_ckpt2.bin" "$STAGED_CKPT2"; then
  echo "KLOOP ADAMW VERIFIED: the K-loop step-2 AdamW checkpoint is byte-identical to a real carried staged step 2"
else
  echo "KLOOP ADAMW CHECKPOINT MISMATCH:"
  ./.venv/bin/python - <<CKPT
import numpy as np
a=np.fromfile("$SCHED/kloop_adamw_ckpt2.bin",np.float32); b=np.fromfile("$STAGED_CKPT2",np.float32)
print("sizes:",a.size,b.size)
n=min(a.size,b.size); a,b=a[:n],b[:n]; d=np.flatnonzero(a!=b)
print("differing floats:",len(d),"of",n,f"({100*len(d)/max(n,1):.2f}%)  max_abs_diff:",float(np.max(np.abs(a-b))) if n else 0)
if len(d):
    i=int(d[0]); print("first diff float",i,"byte",i*4,"kloop",float(a[i]),"staged",float(b[i]))
CKPT
  exit 1
fi
