#!/bin/bash
# Bound what a caching device allocator could win, before building one.
#
# cuMemFree is a context-wide sync: 18.0s of host time per seq2048 step over 1,782
# calls, 3.28s of it with the GPU idle. This builds the standalone seq2048 step
# twice -- once normally, once with cuda_mem_free as a no-op -- and reports wall
# time and peak device memory for each. If the leak run OOMs, a never-shrinking
# cache is not viable; if it is much faster, the allocator is the next slice.
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

PREFIX=${PREFIX:-nanochat_d24_speedrun_seq2048}
DEV=${DEV:-1}

build_and_run() {
  tag=$1; shift
  BENCHMARK_PREFIX=$PREFIX \
  FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_RACE=1 \
  D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 D24_INRUNTIME_REDUCE=1 D24_LEAN=1 \
    bash build/build_test_d24_runtime_plan_skeleton.sh > "${tag}_build.log" 2>&1

  nasm -Iasm/ -f elf64 "$@" asm/cuda.asm -o build/cuda.o
  nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
  nasm -Iasm/ -f elf64 tools/maddog/fuse_stub.asm -o build/fuse_stub.o
  ld build/sys.o build/cuda.o \
     build/test_d24_runtime_plan_skeleton_fusemuon.o build/fuse_stub.o \
     -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "build/leak_$tag"

  BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
  BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
  BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

  # sample device memory while it runs
  ( while true; do
      nvidia-smi --id=$DEV --query-gpu=memory.used --format=csv,noheader,nounits
      sleep 0.5
    done > "${tag}_mem.txt" ) &
  sampler=$!

  start=$(date +%s.%N)
  set +e
  CUDA_VISIBLE_DEVICES=$DEV "./build/leak_$tag" > "${tag}_run.log" 2>&1
  rc=$?
  set -e
  end=$(date +%s.%N)
  kill $sampler 2>/dev/null || true

  peak=$(sort -n "${tag}_mem.txt" | tail -1)
  echo "$tag: rc=$rc  wall=$(echo "$end - $start" | bc)s  peak_device_mem=${peak}MiB"
  if [ $rc -ne 0 ]; then echo "  --- last lines ---"; tail -4 "${tag}_run.log"; fi
}

echo "=== baseline (cuMemFree active) ==="
build_and_run base
echo "=== leak (cuda_mem_free is a no-op) ==="
build_and_run leak -DCUDA_LEAK_FREE
