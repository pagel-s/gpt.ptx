#!/bin/bash
# Wait (bounded) for the A6000 NVLink pair (GPU1+2) to free, then run the IPC P2P DP
# profile there -- the ONLY fast-P2P pair on this box (Ada cards are cross-socket SYS).
# Captures the NVLink all-reduce timing (PY/PX/PZ) that proves the DP speedup.
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/mnt/STORAGE7/sebastian
MINUTES=${MINUTES:-180}
for i in $(seq 1 "$MINUTES"); do
  m1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null)
  m2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 2>/dev/null)
  if [ "${m1:-9999}" -lt 500 ] && [ "${m2:-9999}" -lt 500 ]; then
    echo "[$(date '+%H:%M:%S')] GPU1+2 free (m1=$m1 m2=$m2) -> NVLink IPC profile"
    KVAL=2 GPUS=1,2 bash "$ROOT/minimalgpt_tc/tools/maddog/dp_profile.sh" > "$ROOT/nvlink_profile.out" 2>&1
    echo "=== NVLINK all-reduce split (PY=export+drain PX=barrier PZ=P2P-DtoD+accum) ==="
    grep -aoE '^P[YXZ] [0-9]+' "$ROOT/dpp_run0.log" 2>/dev/null | awk '{printf "%s %.3fs\n",$1,$2/1e9}'
    echo "=== NVLINK_PROFILE_DONE ==="
    exit 0
  fi
  sleep 60
done
echo "=== GPU1+2 did not both free within ${MINUTES} min (GPU1 likely VLLM); NVLINK_POLL_TIMEOUT ==="
