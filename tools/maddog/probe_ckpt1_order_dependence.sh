#!/bin/bash
# Is the fused K=1 checkpoint (kloop_verify's ckpt_1, the golden's step-1 state)
# order-dependent? kloop_verify runs stage 1 (fused K=2) BEFORE stage 2 (fused
# K=1), and the two share prefix-independent d24_* files. If a K=1 run's
# checkpoint changes depending on whether a K=2 run preceded it, then ckpt_1 is
# contaminated and stage 8 is comparing the K-loop against a bad reference.
#
#   A: fused K=1  (clean)
#   B: fused K=2  (as kloop_verify stage 1)
#   C: fused K=1  (as kloop_verify stage 2, i.e. after B)
#   assert A == C
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

SCHED="tests/benchmark_schedule"
ACKPT="$SCHED/d24_adamw_optimizer_checkpoint_f32.bin"
CVD="${CUDA_VISIBLE_DEVICES:-1}"
export BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"

run_fused() {  # $1 = K
  CUDA_VISIBLE_DEVICES="$CVD" FUSE_KLOOP=1 FUSE_KLOOP_STEPS="$1" FUSE_RESIDENT_STEPS="$1" \
    bash build/build_test_d24_fuse_runtime_full.sh > "fused_k$1.log" 2>&1 || true
  [ -f "$ACKPT" ] || { echo "FATAL: fused K=$1 wrote no checkpoint" >&2; exit 1; }
}

echo "=== A: fused K=1 on a clean tree ==="
run_fused 1
cp "$ACKPT" "$SCHED/probe_ckpt1_A.bin"
echo "    A captured"

echo "=== B: fused K=2 (kloop_verify's stage 1) ==="
run_fused 2
echo "    B done (its checkpoint is a 2-step one; ignored)"

echo "=== C: fused K=1 again, now after a K=2 run ==="
run_fused 1
cp "$ACKPT" "$SCHED/probe_ckpt1_C.bin"
echo "    C captured"

echo "=== verdict ==="
if cmp -s "$SCHED/probe_ckpt1_A.bin" "$SCHED/probe_ckpt1_C.bin"; then
  echo "CKPT1 ORDER-INDEPENDENT: a K=1 run gives the same checkpoint either way."
  echo "So ckpt_1 is a sound reference and the stage-8 mismatch is a real K-loop bug."
else
  echo "CKPT1 IS ORDER-DEPENDENT: $(cmp "$SCHED/probe_ckpt1_A.bin" "$SCHED/probe_ckpt1_C.bin" 2>&1 | head -1)"
  echo "kloop_verify runs stage 1 (K=2) before stage 2 (K=1), so its ckpt_1 is"
  echo "contaminated and stage 8 compares the K-loop against a bad reference."
fi
