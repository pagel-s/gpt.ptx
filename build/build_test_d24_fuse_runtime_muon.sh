#!/bin/bash
# Phase 3 S3 Slice 2 — the REAL single-process fusion: one binary does
# forward -> backward -> in-runtime reduce (S1) -> resident Muon update, with the
# reduced gradient handed to Muon ON-DEVICE (never round-tripped through disk).
# The runtime, built with -DFUSE_MUON, keeps d_reduced + context + module alive
# past the reduce finalize and jmp's to muon_fused_entry (which device-copies its
# matrix-row grad slices straight from d_reduced).
#
# Verification: the runtime STILL emits d24_frontier_reduced to disk (S1), so we
# build a standalone resident Muon golden from that exact file and assert the
# fused-runtime Muon checkpoint is byte-identical. Since d_reduced == the bytes
# written to disk, a match proves the handoff is faithful.
#
# Run on maddog (48GB): peak = runtime workspace + d_reduced (~2.9GB) + Muon
# resident state (~11GB). Assumes the speedrun schedule already exists.
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
K="${FUSE_RESIDENT_STEPS:-2}"
SCHED="tests/benchmark_schedule"
GRAD="$SCHED/d24_frontier_reduced_parameter_grads_f32.bin"
CKPT="$SCHED/d24_muon_gate_optimizer_checkpoint_f32.bin"
BIN="build/test_d24_fuse_runtime_muon"
export BENCHMARK_PREFIX

echo "=== [1/6] Building fused runtime .o (FUSE_MUON + in-runtime reduce) ==="
FUSE_MUON_BUILD=1 D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh

echo "=== [2/6] Building fused Muon .o (FUSE_MUON, resident K=${K}) ==="
FUSE_MUON_BUILD=1 MUON_RESIDENT_STEPS="${K}" D24_REUSE_D24_GRADIENTS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== [3/6] Linking fused runtime+Muon binary ==="
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "$BIN"

echo "=== [4/6] Writing runtime manifests + running fused binary ==="
# the FUSE .o build skips these (they live after its early-exit); regenerate here.
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_runtime_manifest.py
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_dataloader_manifest.py
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_generation_manifest.py
rm -f "$GRAD" "$CKPT"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "./$BIN"
for f in "$GRAD" "$CKPT"; do
  if [ ! -f "$f" ]; then echo "fused runtime did not write $f" >&2; exit 1; fi
done
cp "$CKPT" "$SCHED/d24_muon_fused_runtime_checkpoint_f32.bin"
echo "fused runtime emitted the reduced gradient AND wrote the Muon checkpoint"

echo "=== [5/6] Rebuilding standalone resident Muon golden from the emitted grad (K=${K}) ==="
D24_REUSE_D24_GRADIENTS=1 D24_SKIP_REFERENCE_CHECKS=1 MUON_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== [6/6] Verifying fused-runtime Muon == standalone resident Muon ==="
if cmp -s "$SCHED/d24_muon_fused_runtime_checkpoint_f32.bin" "$CKPT"; then
  echo "FUSE RUNTIME+MUON VERIFIED (K=${K}): single-process fwd->bwd->reduce->Muon byte-identical to the staged pipeline"
else
  echo "FUSE RUNTIME+MUON MISMATCH: fused checkpoint differs from standalone resident"; exit 1
fi
