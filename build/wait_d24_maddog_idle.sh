#!/bin/bash
set -e

REMOTE_HOST="${D24_REMOTE_HOST:-sebastian@maddog2020.chem.gla.ac.uk}"
REMOTE_CACHE="${D24_REMOTE_CACHE:-/mnt/STORAGE7/sebastian/minimalgpt_artifacts}"
REMOTE_OUTPUT_CACHE="${D24_REMOTE_OUTPUT_CACHE:-${REMOTE_CACHE}}"
REMOTE_LOG_DIR="${D24_REMOTE_LOG_DIR:-${REMOTE_CACHE}/logs}"
REMOTE_REPO="${D24_REMOTE_REPO:-/mnt/STORAGE7/sebastian/minimalgpt}"
POLL_SECONDS="${D24_REMOTE_POLL_SECONDS:-60}"
MAX_POLLS="${D24_REMOTE_MAX_POLLS:-1}"
RUN_GATE="${D24_REMOTE_RUN_GATE:-0}"
DETACH="${D24_REMOTE_DETACH:-0}"

print_remote_compute_owners() {
  ssh "${REMOTE_HOST}" "pids=\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits); seen=''; for pid in \${pids}; do case \" \${seen} \" in *\" \${pid} \"*) continue ;; esac; seen=\"\${seen} \${pid}\"; ps -p \"\${pid}\" -o user=,uid=,pid=,ppid=,etime=,stat=,comm=,args=; done"
}

poll=0
while true; do
  poll=$((poll + 1))
  echo "Checking remote GPU compute occupancy on ${REMOTE_HOST} (${poll}/${MAX_POLLS})..."
  remote_gpu_summary="$(ssh "${REMOTE_HOST}" "gpu_count=\$(nvidia-smi -L | wc -l); compute_apps=\$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits); printf 'gpu_count=%s\n' \"\${gpu_count}\"; if [ -n \"\${compute_apps}\" ]; then printf '%s\n' \"\${compute_apps}\"; fi")"
  printf '%s\n' "${remote_gpu_summary}"
  remote_gpu_count="$(printf '%s\n' "${remote_gpu_summary}" | sed -n 's/^gpu_count=//p')"
  remote_compute_apps="$(printf '%s\n' "${remote_gpu_summary}" | sed '/^gpu_count=/d')"

  if [ "${remote_gpu_count}" != "6" ]; then
    echo "Expected 6 remote GPUs, found ${remote_gpu_count}."
    exit 1
  fi
  if [ -z "${remote_compute_apps}" ]; then
    echo "Remote GPUs are idle. Running full readiness check..."
    bash build/check_d24_maddog_readiness.sh
    if [ "${RUN_GATE}" != "1" ]; then
      echo "Remote readiness passed; not launching CUDA because D24_REMOTE_RUN_GATE is not 1."
      echo "To run the remote prebuilt gate after the same idle check:"
      echo "  D24_REMOTE_RUN_GATE=1 bash build/wait_d24_maddog_idle.sh"
      exit 0
    fi
    echo "Launching remote prebuilt D24 CUDA gate..."
    exec ssh "${REMOTE_HOST}" "cd '${REMOTE_REPO}' && D24_ARTIFACT_CACHE='${REMOTE_CACHE}' D24_OUTPUT_CACHE='${REMOTE_OUTPUT_CACHE}' D24_LOG_DIR='${REMOTE_LOG_DIR}' D24_DETACH='${DETACH}' bash build/run_d24_logged_prebuilt.sh"
  fi
  echo "Remote compute process owners:"
  print_remote_compute_owners

  if [ "${poll}" -ge "${MAX_POLLS}" ]; then
    echo "Remote GPU compute processes are still active; not launching CUDA."
    echo "Increase D24_REMOTE_MAX_POLLS to keep waiting."
    exit 1
  fi
  sleep "${POLL_SECONDS}"
done
