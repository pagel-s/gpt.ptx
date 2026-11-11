#!/bin/bash
# Launch the inter-process GPU all-reduce test across WORLD GPUs (physical ids in GPUS).
# Each rank runs on one GPU; all sum a device buffer via the shared mmap + spin barrier.
# Expected: every rank prints "ALLREDUCE PASS rank R sample[0]=<world*(world+1)/2*1000>".
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/mnt/STORAGE7/sebastian
SHM=$ROOT/allreduce_shm.bin
WORLD=${WORLD:-2}
GPUS=${GPUS:-2,4}                 # physical GPU ids, comma list, length == WORLD
TOTAL=$((128 + 8*4096))           # must match TOTAL_BYTES in the asm
cd "$ROOT/minimalgpt_tc" || exit 1
rm -f "$SHM"; truncate -s "$TOTAL" "$SHM"
IFS=',' read -ra G <<< "$GPUS"
pids=()
for r in $(seq 0 $((WORLD-1))); do
  CUDA_VISIBLE_DEVICES=${G[$r]} ./build/test_allreduce "$r" "$WORLD" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "=== all-reduce done (WORLD=$WORLD GPUS=$GPUS) rc=$rc ==="
