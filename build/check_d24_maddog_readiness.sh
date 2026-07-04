#!/bin/bash
set -e

REMOTE_HOST="${D24_REMOTE_HOST:-sebastian@maddog2020.chem.gla.ac.uk}"
REMOTE_CACHE="${D24_REMOTE_CACHE:-/mnt/STORAGE7/sebastian/minimalgpt_artifacts}"
REMOTE_OUTPUT_CACHE="${D24_REMOTE_OUTPUT_CACHE:-${REMOTE_CACHE}}"
REMOTE_LOG_DIR="${D24_REMOTE_LOG_DIR:-${REMOTE_CACHE}/logs}"
SOURCE_CACHE="${D24_SOURCE_CACHE:-/mnt/d/minimalgpt_artifacts}"
LOCAL_REPO="${D24_LOCAL_REPO:-$(pwd)}"
REMOTE_REPO="${D24_REMOTE_REPO:-/mnt/STORAGE7/sebastian/minimalgpt}"
TARGET_CACHE="${REMOTE_HOST}:${REMOTE_CACHE}"
PROMOTE_COMMAND="./.venv/bin/python tools/promote_d24_artifact_cache.py --source-cache ${SOURCE_CACHE} --target-cache ${TARGET_CACHE}"
VERIFY_COMMAND="./.venv/bin/python tools/promote_d24_artifact_cache.py --source-cache ${SOURCE_CACHE} --target-cache ${TARGET_CACHE} --verify-only"
SYNC_COMMAND="rsync -a --exclude '.git' --exclude '.venv' --exclude 'build/*.o' --exclude 'build/test_*' --exclude 'tests/benchmark_schedule/*.bin' --exclude 'tests/benchmark_schedule/*.meta' --exclude 'tests/benchmark_schedule/.*.bin.*' --exclude 'tests/benchmark_schedule/.gen_benchmark_schedule.lock' ${LOCAL_REPO}/ ${REMOTE_HOST}:${REMOTE_REPO}/"
PREBUILT_SYNC_COMMAND="rsync -a build/test_d24_runtime_plan_skeleton build/test_d24_gradient_reduction build/test_d24_muon_gate_optimizer build/test_d24_adamw_optimizer ${REMOTE_HOST}:${REMOTE_REPO}/build/"
GENERATED_OUTPUT_SYNC_COMMAND="rsync -a ${SOURCE_CACHE}/benchmark_schedule/generated_outputs/ ${REMOTE_HOST}:${REMOTE_CACHE}/benchmark_schedule/generated_outputs/"
PYTHON_SETUP_COMMAND="ssh ${REMOTE_HOST} 'cd ${REMOTE_REPO} && mkdir -p .venv/bin && ln -sf /usr/bin/python3 .venv/bin/python'"
REMOTE_REBUILD_NOTE="NASM is only needed for remote rebuilds; maddog no-sudo runs should use synced prebuilt D24 binaries."

print_remote_compute_owners() {
  ssh "${REMOTE_HOST}" "pids=\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits); seen=''; for pid in \${pids}; do case \" \${seen} \" in *\" \${pid} \"*) continue ;; esac; seen=\"\${seen} \${pid}\"; ps -p \"\${pid}\" -o user=,uid=,pid=,ppid=,etime=,stat=,comm=,args=; done"
}

echo "Checking local D24 artifact source cache..."
./.venv/bin/python tools/promote_d24_artifact_cache.py \
  --source-cache "${SOURCE_CACHE}" \
  --verify-source-only

if [ "${D24_REMOTE_DRY_RUN:-0}" = "1" ]; then
  echo "D24 remote readiness dry-run passed."
  echo "Remote cache target: ${TARGET_CACHE}"
  echo "Remote cache promotion command:"
  echo "  ${PROMOTE_COMMAND}"
  echo "Remote cache verification command:"
  echo "  ${VERIFY_COMMAND}"
  echo "Remote repo sync command:"
  echo "  ${SYNC_COMMAND}"
  echo "Remote prebuilt D24 binary sync command:"
  echo "  ${PREBUILT_SYNC_COMMAND}"
  echo "Optional remote generated-output cache sync for CPU-only preflight:"
  echo "  ${GENERATED_OUTPUT_SYNC_COMMAND}"
  echo "Remote Python shim command if .venv is absent and system python3 has numpy:"
  echo "  ${PYTHON_SETUP_COMMAND}"
  echo "Remote rebuild note:"
  echo "  ${REMOTE_REBUILD_NOTE}"
  echo "Remote GPU/storage readiness check:"
  echo "  bash build/check_d24_maddog_readiness.sh"
  echo "Remote wait-and-run command after syncing prebuilt binaries; logs go to ${REMOTE_LOG_DIR}:"
  echo "  D24_REMOTE_RUN_GATE=1 bash build/wait_d24_maddog_idle.sh"
  echo "Remote detached wait-and-run command for long runs:"
  echo "  D24_REMOTE_RUN_GATE=1 D24_REMOTE_DETACH=1 bash build/wait_d24_maddog_idle.sh"
  echo "Remote CPU preflight command:"
  echo "  ssh ${REMOTE_HOST} 'cd ${REMOTE_REPO} && D24_ARTIFACT_CACHE=${REMOTE_CACHE} D24_OUTPUT_CACHE=${REMOTE_OUTPUT_CACHE} D24_CPU_PREFLIGHT=1 bash build/run_d24_optimizer_dispatch_prebuilt.sh'"
  echo "Remote CUDA gate command with prebuilt binaries:"
  echo "  ssh ${REMOTE_HOST} 'cd ${REMOTE_REPO} && D24_ARTIFACT_CACHE=${REMOTE_CACHE} D24_OUTPUT_CACHE=${REMOTE_OUTPUT_CACHE} bash build/run_d24_optimizer_dispatch_prebuilt.sh'"
  exit 0
fi

echo "Verifying remote D24 artifact cache..."
if ! ./.venv/bin/python tools/promote_d24_artifact_cache.py \
  --source-cache "${SOURCE_CACHE}" \
  --target-cache "${TARGET_CACHE}" \
  --verify-only; then
  echo "Remote D24 artifact cache verification failed."
  echo "Promote the validated cache, then rerun this readiness check:"
  echo "  ${PROMOTE_COMMAND}"
  exit 1
fi

echo "Checking remote repo checkout..."
if ! ssh "${REMOTE_HOST}" "test -f '${REMOTE_REPO}/build/build_test_d24_optimizer_dispatch.sh'"; then
  echo "Remote repo checkout is missing or incomplete."
  echo "Sync the current working tree, then rerun this readiness check:"
  echo "  ${SYNC_COMMAND}"
  exit 1
fi

echo "Checking remote Python and build tool prerequisites..."
remote_prereq_summary="$(ssh "${REMOTE_HOST}" "cd '${REMOTE_REPO}' && if [ -x ./.venv/bin/python ] && ./.venv/bin/python -c 'import numpy' >/dev/null 2>&1; then echo python=ok; else echo python=missing_or_no_numpy; fi; if command -v nasm >/dev/null 2>&1; then echo nasm=ok; else echo nasm=missing; fi; if [ -x build/run_d24_optimizer_dispatch_prebuilt.sh ] && [ -x build/test_d24_runtime_plan_skeleton ] && [ -x build/test_d24_gradient_reduction ] && [ -x build/test_d24_muon_gate_optimizer ] && [ -x build/test_d24_adamw_optimizer ]; then echo prebuilt=ok; else echo prebuilt=missing; fi; if command -v ld >/dev/null 2>&1; then echo ld=ok; else echo ld=missing; fi")"
printf '%s\n' "${remote_prereq_summary}"
if ! printf '%s\n' "${remote_prereq_summary}" | grep -qx "python=ok"; then
  echo "Remote .venv Python is missing or cannot import numpy."
  echo "If /usr/bin/python3 has numpy, create the expected script shim:"
  echo "  ${PYTHON_SETUP_COMMAND}"
  exit 1
fi
if ! printf '%s\n' "${remote_prereq_summary}" | grep -qx "nasm=ok" \
  && ! printf '%s\n' "${remote_prereq_summary}" | grep -qx "prebuilt=ok"; then
  echo "Remote NASM is missing and prebuilt D24 binaries are not synced."
  echo "${REMOTE_REBUILD_NOTE}"
  echo "Sync locally verified prebuilt D24 binaries:"
  echo "  ${PREBUILT_SYNC_COMMAND}"
  exit 1
fi
if ! printf '%s\n' "${remote_prereq_summary}" | grep -qx "ld=ok"; then
  echo "Remote linker ld is missing; install binutils before running build gates."
  exit 1
fi

echo "Checking remote storage and GPU state..."
ssh "${REMOTE_HOST}" "hostname; df -h '${REMOTE_CACHE}'; nvidia-smi"

echo "Checking remote six-GPU idle compute state..."
remote_gpu_summary="$(ssh "${REMOTE_HOST}" "gpu_count=\$(nvidia-smi -L | wc -l); compute_apps=\$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits); printf 'gpu_count=%s\n' \"\${gpu_count}\"; if [ -n \"\${compute_apps}\" ]; then printf '%s\n' \"\${compute_apps}\"; fi")"
printf '%s\n' "${remote_gpu_summary}"
remote_gpu_count="$(printf '%s\n' "${remote_gpu_summary}" | sed -n 's/^gpu_count=//p')"
remote_compute_apps="$(printf '%s\n' "${remote_gpu_summary}" | sed '/^gpu_count=/d')"
if [ "${remote_gpu_count}" != "6" ]; then
  echo "Expected 6 remote GPUs, found ${remote_gpu_count}."
  exit 1
fi
if [ -n "${remote_compute_apps}" ]; then
  echo "Remote compute process owners:"
  print_remote_compute_owners
  echo "Remote GPU compute processes are active; not ready for CUDA gate."
  exit 1
fi

echo "D24 maddog readiness checks passed."
echo "Remote CPU preflight command:"
echo "  ssh ${REMOTE_HOST} 'cd ${REMOTE_REPO} && D24_ARTIFACT_CACHE=${REMOTE_CACHE} D24_OUTPUT_CACHE=${REMOTE_OUTPUT_CACHE} D24_CPU_PREFLIGHT=1 bash build/run_d24_optimizer_dispatch_prebuilt.sh'"
echo "Remote wait-and-run command with logs in ${REMOTE_LOG_DIR}:"
echo "  D24_REMOTE_RUN_GATE=1 bash build/wait_d24_maddog_idle.sh"
echo "Remote detached wait-and-run command for long runs:"
echo "  D24_REMOTE_RUN_GATE=1 D24_REMOTE_DETACH=1 bash build/wait_d24_maddog_idle.sh"
echo "Remote CUDA gate command with prebuilt binaries:"
echo "  ssh ${REMOTE_HOST} 'cd ${REMOTE_REPO} && D24_ARTIFACT_CACHE=${REMOTE_CACHE} D24_OUTPUT_CACHE=${REMOTE_OUTPUT_CACHE} bash build/run_d24_optimizer_dispatch_prebuilt.sh'"
