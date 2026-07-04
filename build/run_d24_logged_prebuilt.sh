#!/bin/bash
set -e

LOG_DIR="${D24_LOG_DIR:-${D24_REMOTE_LOG_DIR:-${D24_ARTIFACT_CACHE:-tests/benchmark_schedule}/logs}}"
RUN_STAMP="${D24_RUN_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_PATH="${D24_RUN_LOG:-${LOG_DIR}/d24_prebuilt_${RUN_STAMP}.log}"
LAUNCHER_LOG="${LOG_PATH}.launcher"

mkdir -p "${LOG_DIR}"

if [ "${D24_DETACH:-0}" = "1" ]; then
  D24_DETACH=0 D24_RUN_LOG="${LOG_PATH}" nohup bash "$0" >"${LAUNCHER_LOG}" 2>&1 &
  echo "D24 prebuilt gate detached; pid=$! log=${LOG_PATH} launcher_log=${LAUNCHER_LOG}"
  exit 0
fi

set -o pipefail
echo "D24 prebuilt gate log: ${LOG_PATH}"
bash build/run_d24_optimizer_dispatch_prebuilt.sh 2>&1 | tee "${LOG_PATH}"
