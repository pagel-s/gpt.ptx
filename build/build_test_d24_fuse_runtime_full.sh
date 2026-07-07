#!/bin/bash
# Phase 3 S3 Slice 3b-ii — full single-process fusion of BOTH optimizers into the
# runtime: one binary does forward -> backward -> in-runtime reduce -> resident
# AdamW -> resident Muon, all sharing one CUDA context. The runtime jmp's to
# adamw_fused_entry (reuses ctx+module, assembles its grad on-device), which when
# done jmp's to muon_fused_entry (consumes d_reduced on-device). Disjoint param
# sets (AdamW = embeddings/head/scalars, Muon = matrices), so order is immaterial.
#
# Verification: the fused AdamW checkpoint == standalone FUSE_ADAMW resident, and
# the fused Muon checkpoint == standalone resident Muon (both already proven
# byte-identical to the file pipeline). Run on maddog (48GB); the AdamW grad is
# the same compile-time source both fused and standalone consume.
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
K="${FUSE_RESIDENT_STEPS:-2}"
SCHED="tests/benchmark_schedule"
GRAD="$SCHED/d24_frontier_reduced_parameter_grads_f32.bin"
ACKPT="$SCHED/d24_adamw_optimizer_checkpoint_f32.bin"
MCKPT="$SCHED/d24_muon_gate_optimizer_checkpoint_f32.bin"
BIN="build/test_d24_fuse_runtime_full"
export BENCHMARK_PREFIX

echo "=== [1/7] Building fused runtime .o (FUSE_MUON + FUSE_ADAMW chain + reduce) ==="
# FUSE_KLOOP=1 (env) additionally stages the forward's matrix params from a
# resident on-device frontier source (component 3a); checkpoints must stay
# byte-identical (resident source == disk source content).
FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP="${FUSE_KLOOP:-0}" \
  D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh

echo "=== [2/7] Building chained AdamW .o (FUSE_ADAMW_CHAIN, resident K=${K}) ==="
# FUSE_KLOOP (env): one resident step per outer iteration, K = FUSE_KLOOP_STEPS.
FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP="${FUSE_KLOOP:-0}" FUSE_KLOOP_STEPS="${FUSE_KLOOP_STEPS:-1}" \
  D24_ADAMW_RESIDENT_STEPS="${K}" D24_REUSE_D24_RUNTIME=1 \
  bash build/build_test_d24_adamw_optimizer.sh

echo "=== [3/7] Building fused Muon .o (FUSE_MUON, resident K=${K}) ==="
FUSE_MUON_BUILD=1 FUSE_KLOOP="${FUSE_KLOOP:-0}" FUSE_KLOOP_STEPS="${FUSE_KLOOP_STEPS:-1}" \
  MUON_RESIDENT_STEPS="${K}" D24_REUSE_D24_GRADIENTS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== [4/7] Linking fused runtime+AdamW+Muon binary ==="
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o \
  build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "$BIN"

echo "=== [5/7] Writing runtime manifests + running the fused binary ==="
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_runtime_manifest.py
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_dataloader_manifest.py
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_generation_manifest.py
rm -f "$GRAD" "$ACKPT" "$MCKPT"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "./$BIN"
for f in "$GRAD" "$ACKPT" "$MCKPT"; do
  if [ ! -f "$f" ]; then echo "fused binary did not write $f" >&2; exit 1; fi
done
cp "$ACKPT" "$SCHED/d24_adamw_fusedfull_checkpoint_f32.bin"
cp "$MCKPT" "$SCHED/d24_muon_fusedfull_checkpoint_f32.bin"
echo "fused runtime ran both optimizers; stashed both checkpoints"

echo "=== [6/7] Standalone goldens (FUSE_ADAMW resident + resident Muon, K=${K}) ==="
FUSE_ADAMW=1 D24_SKIP_REFERENCE_CHECKS=1 D24_ADAMW_RESIDENT_STEPS="${K}" D24_REUSE_D24_RUNTIME=1 \
  bash build/build_test_d24_adamw_optimizer.sh
D24_REUSE_D24_GRADIENTS=1 D24_SKIP_REFERENCE_CHECKS=1 MUON_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== [7/7] Verifying fused == standalone (both checkpoints byte-identical) ==="
fail=0
if cmp -s "$SCHED/d24_adamw_fusedfull_checkpoint_f32.bin" "$ACKPT"; then
  echo "OK   AdamW checkpoint (fused runtime == standalone FUSE_ADAMW resident)"
else
  echo "FAIL AdamW checkpoint differs"; fail=1
fi
if cmp -s "$SCHED/d24_muon_fusedfull_checkpoint_f32.bin" "$MCKPT"; then
  echo "OK   Muon checkpoint (fused runtime == standalone resident Muon)"
else
  echo "FAIL Muon checkpoint differs"; fail=1
fi
if [ "${fail}" -eq 0 ]; then
  echo "FUSE RUNTIME FULL VERIFIED (K=${K}): fwd->bwd->reduce->AdamW->Muon single process byte-identical to the staged pipeline"
else
  echo "FUSE RUNTIME FULL MISMATCH"; exit 1
fi
