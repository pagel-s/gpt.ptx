#!/bin/bash
# Phase 3 S3 Slice 1 — verify the Muon on-device gradient handoff in isolation.
# The driver uploads the disk frontier-reduced gradient into a resident device
# buffer and jmp's into the fused Muon (which device-copies each matrix-row grad
# slice instead of reading it from disk). We then assert the fused checkpoint is
# byte-identical to a standalone resident Muon run over the same disk gradient.
#
# Run on maddog (48GB). Assumes the speedrun schedule + frontier-reduced grad
# already exist (default reuse=1).
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
K="${FUSE_RESIDENT_STEPS:-2}"
SCHED="tests/benchmark_schedule"
GRAD="$SCHED/d24_frontier_reduced_parameter_grads_f32.bin"
CKPT="$SCHED/d24_muon_gate_optimizer_checkpoint_f32.bin"
export D24_REUSE_D24_GRADIENTS="${D24_REUSE_D24_GRADIENTS:-1}"
export BENCHMARK_PREFIX

if [ ! -f "$GRAD" ]; then
  echo "missing frontier-reduced gradient: $GRAD (generate the speedrun first)" >&2
  exit 1
fi
FUSE_GRAD_BYTES=$(stat -c %s "$GRAD")
echo "frontier-reduced gradient: $FUSE_GRAD_BYTES bytes"

echo "=== [1/5] Building fused Muon .o (FUSE_MUON, resident K=${K}) ==="
FUSE_MUON_BUILD=1 MUON_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== [2/5] Building sys/cuda/driver .o ==="
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 -DFUSE_GRAD_BYTES="${FUSE_GRAD_BYTES}" \
  tests/test_d24_fuse_muon_driver.asm -o build/test_d24_fuse_muon_driver.o

echo "=== [3/5] Linking fuse-muon binary (driver -> muon_fused_entry) ==="
ld build/sys.o build/cuda.o \
  build/test_d24_fuse_muon_driver.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 \
  -o build/test_d24_fuse_muon

echo "=== [4/5] Running fused binary + stashing its checkpoint ==="
rm -f "$CKPT"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" ./build/test_d24_fuse_muon
if [ ! -f "$CKPT" ]; then echo "fused binary did not write $CKPT" >&2; exit 1; fi
cp "$CKPT" "$SCHED/d24_muon_fused_checkpoint_f32.bin"
echo "stashed fused checkpoint"

echo "=== [5/5] Rebuilding standalone resident Muon golden (K=${K}) ==="
D24_SKIP_REFERENCE_CHECKS=1 MUON_RESIDENT_STEPS="${K}" \
  bash build/build_test_d24_muon_gate_optimizer.sh

echo "=== Verifying fused == standalone resident (byte-identical) ==="
if cmp -s "$SCHED/d24_muon_fused_checkpoint_f32.bin" "$CKPT"; then
  echo "FUSE MUON VERIFIED (K=${K}): on-device gradient handoff byte-identical to disk-fed resident Muon"
else
  echo "FUSE MUON MISMATCH: fused checkpoint differs from standalone resident"; exit 1
fi
