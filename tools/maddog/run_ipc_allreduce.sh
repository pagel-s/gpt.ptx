#!/bin/bash
# Launch the CUDA IPC P2P test across WORLD GPUs. ALL processes get the SAME
# CUDA_VISIBLE_DEVICES=$GPUS (both/all GPUs visible -- required for cross-GPU IPC), and
# each rank r selects device r (cuDeviceGet(rank)). Use a P2P-capable set:
#   GPUS=0,4 (RTX 6000 Ada PCIe-P2P) or GPUS=1,2 (A6000 NVLink). NOT cross-island.
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/mnt/STORAGE7/sebastian
SHM=/dev/shm/ipc_allreduce_shm.bin
WORLD=${WORLD:-2}; GPUS=${GPUS:-0,4}
TOTAL=$((128 + 8*64))
cd "$ROOT/minimalgpt_tc" || exit 1
rm -f "$SHM"; truncate -s "$TOTAL" "$SHM"
export CUDA_VISIBLE_DEVICES=$GPUS      # ALL ranks see ALL GPUs (IPC needs mutual visibility)
pids=()
for r in $(seq 0 $((WORLD-1))); do
  ./build/test_ipc_allreduce "$r" "$WORLD" & pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "=== IPC all-reduce done (WORLD=$WORLD GPUS=$GPUS) rc=$rc ==="
