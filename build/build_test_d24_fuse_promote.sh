#!/bin/bash
# Phase 3 S3 Slice 3a-ii component 2 — verify the on-device frontier PROMOTE
# (source re-layout) against a Python reference. Generates a Muon checkpoint,
# runs the GPU promote, and byte-checks its output. Run on maddog (48GB: the
# 2.9GB output buffer + 2.9GB Muon-checkpoint read region are resident on device).
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
SCHED="tests/benchmark_schedule"
SRC="$SCHED/${BENCHMARK_PREFIX}_frontier_parameter_source_f32.bin"
CKPT="$SCHED/d24_muon_gate_optimizer_checkpoint_f32.bin"
export BENCHMARK_PREFIX

if [ ! -f "$SRC" ]; then echo "missing frontier source: $SRC" >&2; exit 1; fi

echo "=== [1/4] Generating a Muon checkpoint (standard resident-off run) ==="
D24_REUSE_D24_GRADIENTS="${D24_REUSE_D24_GRADIENTS:-1}" D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh
if [ ! -f "$CKPT" ]; then echo "Muon run did not produce $CKPT" >&2; exit 1; fi

echo "=== [2/4] Deriving sizes ==="
FUSE_SOURCE_BYTES=$(stat -c %s "$SRC")
FUSE_OUT_BYTES=$(./.venv/bin/python - <<PY
import numpy as np
s=np.fromfile("$SCHED/${BENCHMARK_PREFIX}_frontier_parameter_stream_i64.bin",np.int64).reshape(-1,11)
print(int((s[:,7]+s[:,10]).max()))
PY
)
echo "source=$FUSE_SOURCE_BYTES out=$FUSE_OUT_BYTES"

echo "=== [3/4] Building + running the on-device promote ==="
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 -DFUSE_SOURCE_BYTES="${FUSE_SOURCE_BYTES}" -DFUSE_OUT_BYTES="${FUSE_OUT_BYTES}" \
  tests/test_d24_fuse_promote.asm -o build/test_d24_fuse_promote.o
ld build/sys.o build/cuda.o build/test_d24_fuse_promote.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_d24_fuse_promote
rm -f "$SCHED/d24_fuse_promoted_source_f32.bin"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" ./build/test_d24_fuse_promote

echo "=== [4/4] Byte-verifying vs the reference re-layout ==="
BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/check_d24_fuse_promote.py
