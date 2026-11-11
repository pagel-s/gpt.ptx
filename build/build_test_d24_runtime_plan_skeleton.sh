#!/bin/bash
set -e

BENCHMARK_PREFIX="${BENCHMARK_PREFIX:-nanochat_d24_speedrun}"
D24_FRONTIER_SEED_FROM_MICROBATCH="${D24_FRONTIER_SEED_FROM_MICROBATCH:-0}"
D24_FORWARD_BF16="${D24_FORWARD_BF16:-0}"
D24_FRONTIER_BF16="${D24_FRONTIER_BF16:-0}"
BF16_SUFFIX=""
if [ "${D24_FORWARD_BF16}" = "1" ]; then BF16_SUFFIX="_fwbf16"; fi
if [ "${D24_FRONTIER_BF16}" = "1" ]; then BF16_SUFFIX="${BF16_SUFFIX}_frbf16"; fi
# Phase 3 S1: in-runtime gradient reduction. Default 0 keeps today's byte-unchanged
# image-writing behavior; 1 makes the runtime accumulate the reduced parameter
# gradient on-device and emit d24_frontier_reduced_parameter_grads_f32.bin directly.
D24_INRUNTIME_REDUCE="${D24_INRUNTIME_REDUCE:-0}"
REDUCE_SUFFIX=""
if [ "${D24_INRUNTIME_REDUCE}" = "1" ]; then REDUCE_SUFFIX="_inred"; fi
BF16_SUFFIX="${BF16_SUFFIX}${REDUCE_SUFFIX}"
# Phase 3 S3 Slice 2: build the runtime .o only, with -DFUSE_MUON so it keeps the
# reduced gradient + context resident and jmp's to muon_fused_entry instead of
# tearing down. The fuse harness links it with the FUSE_MUON muon .o.
FUSE_MUON_BUILD="${FUSE_MUON_BUILD:-0}"
FUSE_ADAMW_CHAIN="${FUSE_ADAMW_CHAIN:-0}"
FUSE_DEFINES=()
# bf16 activation storage (Slice 1: MLP activation). Bare -D since the asm uses %ifdef.
D24_BF16_ACT="${D24_BF16_ACT:-0}"
if [ "${D24_BF16_ACT}" = "1" ]; then FUSE_DEFINES+=("-DD24_BF16_ACT"); fi
if [ "${NATIVE_EMBEDDINGS:-0}" = "1" ]; then FUSE_DEFINES+=("-DNATIVE_EMBEDDINGS"); fi
# Block-diagonal (same-document) attention masking for packed-sequence training. Off by default.
# D24_SUBSEQ_LEN is the document length within the token_rows block; default (unset) = seq_len (no-op).
D24_BLOCK_DIAG="${D24_BLOCK_DIAG:-0}"
if [ "${D24_BLOCK_DIAG}" = "1" ]; then FUSE_DEFINES+=("-DD24_BLOCK_DIAG"); fi
if [ -n "${D24_SUBSEQ_LEN}" ]; then FUSE_DEFINES+=("-DD24_SUBSEQ_LEN=${D24_SUBSEQ_LEN}"); fi
# data-parallel: DP world size (>1 enables the in-runtime cross-GPU all-reduce) + this rank
if [ -n "${D24_DP_WORLD}" ]; then FUSE_DEFINES+=("-DD24_DP_WORLD=${D24_DP_WORLD}"); fi
if [ -n "${D24_DP_RANK}" ]; then FUSE_DEFINES+=("-DD24_DP_RANK=${D24_DP_RANK}"); fi
if [ -n "${D24_DP_ADAMW_ALLREDUCE}" ]; then FUSE_DEFINES+=("-DD24_DP_ADAMW_ALLREDUCE=${D24_DP_ADAMW_ALLREDUCE}"); fi
if [ -n "${D24_DP_RING}" ]; then FUSE_DEFINES+=("-DD24_DP_RING=${D24_DP_RING}"); fi
if [ "${D24_DP_TRACE}" = "1" ]; then FUSE_DEFINES+=("-DD24_DP_TRACE"); fi
if [ "${FUSE_MUON_BUILD}" = "1" ]; then
  FUSE_DEFINES+=("-DFUSE_MUON")
  BF16_SUFFIX="${BF16_SUFFIX}_fusemuon"
  if [ "${FUSE_ADAMW_CHAIN}" = "1" ]; then
    # route the post-reduce handoff to the resident AdamW phase first (it then
    # jmp's to the Muon phase); both reuse this process's context.
    FUSE_DEFINES+=("-DFUSE_ADAMW")
    BF16_SUFFIX="${BF16_SUFFIX}_adamw"
  fi
fi
FUSE_KLOOP="${FUSE_KLOOP:-0}"
if [ "${FUSE_KLOOP}" = "1" ]; then
  # K-step loop: forward stages matrix params from a resident on-device frontier
  # source (checkpoint layout). Needs its byte size (max checkpoint_off + count).
  FUSE_KLOOP_SOURCE_BYTES=$(bash tools/native_build_info.sh source-bytes "${BENCHMARK_PREFIX}")
  FUSE_DEFINES+=("-DFUSE_KLOOP" "-DFUSE_KLOOP_SOURCE_BYTES=${FUSE_KLOOP_SOURCE_BYTES}")
  # FUSE_KLOOP_STEPS gates the ~2.9GB reduced-grad disk emit to the FINAL step only (both the
  # kloop_skip_emit gate and the DP all-reduce re-emit). It was never forwarded to nasm, so the
  # asm fell back to its default of 1 -> `kloop_step >= 1` was true EVERY step and every step paid
  # a 2.9GB dtoh+pwrite (~10s, GPU idle) that is only needed once. Forward it.
  FUSE_DEFINES+=("-DFUSE_KLOOP_STEPS=${FUSE_KLOOP_STEPS:-1}")
  if [ "${FUSE_PROFILE:-0}" = "1" ]; then
    FUSE_DEFINES+=("-DFUSE_PROFILE")
  fi
  if [ "${FUSE_RACE:-0}" = "1" ]; then
    # race trim: compile out probe dtoh+checksum blocks (verification builds
    # keep them; correctness is held by the bit-exact kloop_verify harness)
    FUSE_DEFINES+=("-DFUSE_RACE")
  fi
  if [ "${FUSE_KLOOP_DUMP:-0}" = "1" ]; then
    # diagnostic: dump step-2 head-end host params at the loop re-entry
    FUSE_DEFINES+=("-DFUSE_KLOOP_DUMP")
  fi
  if [ "${FUSE_KLOOP_LOSS_TRACE:-0}" = "1" ]; then
    # print per-step train CE (x1e6) to stdout; convergence trace only
    FUSE_DEFINES+=("-DFUSE_KLOOP_LOSS_TRACE")
  fi
  if [ "${FUSE_KLOOP_FAIL_TRACE:-0}" = "1" ]; then
    FUSE_DEFINES+=("-DFUSE_KLOOP_FAIL_TRACE")
  fi
  if [ "${FUSE_KLOOP_SKIP_VE_GATHER:-0}" = "1" ]; then
    # diagnostic: on outer steps >=2 keep the stale value-embed seed instead of
    # gathering from the resident AdamW state (isolates the re-entry divergence)
    FUSE_DEFINES+=("-DFUSE_KLOOP_SKIP_VE_GATHER")
  fi
  if [ "${FUSE_KLOOP_SKIP_MIRROR_BUMP:-0}" = "1" ]; then
    # diagnostic: don't invalidate the bf16 weight mirrors at re-entry (reuse the
    # prior step's converted mirrors; correct only when weights are unchanged)
    FUSE_DEFINES+=("-DFUSE_KLOOP_SKIP_MIRROR_BUMP")
  fi
  BF16_SUFFIX="${BF16_SUFFIX}_kloop"
fi
D24_RUNTIME_PLAN_REUSE_BUILD="${D24_RUNTIME_PLAN_REUSE_BUILD:-0}"
D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX:-}"
D24_SKIP_REFERENCE_CHECKS="${D24_SKIP_REFERENCE_CHECKS:-0}"
D24_LEAN="${D24_LEAN:-0}"
LEAN_MARKER="tests/benchmark_schedule/d24_lean_mode.marker"
# lean mode skips the verification-only probe file writes in the runtime, so
# the Python checker (which reads them) cannot run — force it off.
if [ "${D24_LEAN}" = "1" ]; then
  D24_SKIP_REFERENCE_CHECKS=1
  : > "${LEAN_MARKER}"
else
  rm -f "${LEAN_MARKER}"
fi
RUNTIME_SRC="tests/test_d24_runtime_plan_skeleton.asm"
RUNTIME_OBJ="build/test_d24_runtime_plan_skeleton_${BENCHMARK_PREFIX}_seed${D24_FRONTIER_SEED_FROM_MICROBATCH}${BF16_SUFFIX}.o"
RUNTIME_BIN="build/test_d24_runtime_plan_skeleton_${BENCHMARK_PREFIX}_seed${D24_FRONTIER_SEED_FROM_MICROBATCH}${BF16_SUFFIX}"
LOCK_PATH="tests/benchmark_schedule/.d24_runtime_plan_skeleton.lock"

mkdir -p tests/benchmark_schedule
exec 9>"${LOCK_PATH}"
flock 9

# The frontier suffix is runtime state: it is delivered to the prebuilt binary
# through the runtime manifest, never by rewriting assembly sources. The
# dataloader manifest likewise hands the token shard config to the runtime,
# which owns window materialization and cursor advancement.
write_runtime_manifest() {
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" \
    D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX}" \
    ./.venv/bin/python tools/gen_d24_runtime_manifest.py
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" \
    ./.venv/bin/python tools/gen_d24_dataloader_manifest.py
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" \
    ./.venv/bin/python tools/gen_d24_generation_manifest.py
}

clear_stale_outputs() {
  ./.venv/bin/python - "${RUNTIME_SRC}" <<'PY'
from pathlib import Path
import re
import sys

asm = Path(sys.argv[1]).read_text()
for match in re.finditer(
    r'^\s*\w*(?:output|summary|gradient|logits|dres2)\w*_file\s+db\s+"(tests/benchmark_schedule/[^"]+)"',
    asm,
    re.MULTILINE,
):
    path = Path(match.group(1))
    if path.suffix == ".bin":
        path.unlink(missing_ok=True)
PY
}

check_outputs() {
  if [ "${D24_SKIP_REFERENCE_CHECKS}" = "1" ]; then
    echo "${BENCHMARK_PREFIX} runtime plan skeleton completed without Python reference checks."
  else
    echo "Checking ${BENCHMARK_PREFIX} runtime plan skeleton output..."
    BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" D24_FRONTIER_SEED_FROM_MICROBATCH="${D24_FRONTIER_SEED_FROM_MICROBATCH}" D24_FRONTIER_SOURCE_SUFFIX="${D24_FRONTIER_SOURCE_SUFFIX}" D24_FORWARD_BF16="${D24_FORWARD_BF16}" D24_FRONTIER_BF16="${D24_FRONTIER_BF16}" bash build/py_retry.sh tools/check_d24_runtime_plan_skeleton.py
    echo "${BENCHMARK_PREFIX} runtime plan skeleton test passed."
  fi
}

if [ "${D24_RUNTIME_PLAN_REUSE_BUILD}" = "1" ]; then
  if [ ! -x "${RUNTIME_BIN}" ]; then
    echo "cannot reuse missing ${RUNTIME_BIN}" >&2
    exit 1
  fi
  if [ ! -f "tests/benchmark_schedule/${BENCHMARK_PREFIX}_microbatch_plan_i64.bin" ]; then
    echo "cannot reuse missing ${BENCHMARK_PREFIX} microbatch plan" >&2
    exit 1
  fi

  if [ "${NATIVE_EMBEDDINGS:-0}" != "1" ]; then
    echo "Regenerating ${BENCHMARK_PREFIX} D24 microbatch corpus..."
    BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_microbatch_materialization.py
  fi

  echo "Running reused ${BENCHMARK_PREFIX} runtime plan skeleton..."
  write_runtime_manifest
  clear_stale_outputs
  "${RUNTIME_BIN}"

  check_outputs
  exit 0
fi

if [ "${FUSE_MUON_BUILD}" = "1" ] || [ "${D24_SKIP_SCHEDULE_REGEN:-0}" = "1" ]; then
  # reuse the existing manifests + seeds/source (config derivation below reads
  # them); skip the schedule regen so caller-staged params/seeds survive. Used by
  # the K-loop verification harness to build a standalone runtime seeded from a
  # promoted (step-1) source without gen_benchmark_schedule clobbering it.
  echo "Reusing existing ${BENCHMARK_PREFIX} schedule manifests (regen skipped)."
else
  echo "Generating benchmark schedule manifests..."
  bash build/py_retry.sh tools/gen_benchmark_schedule.py

  if [ "${D24_SKIP_REFERENCE_CHECKS}" = "1" ]; then
    echo "Skipping benchmark schedule reference checks."
  else
    echo "Checking benchmark schedule manifests..."
    bash build/py_retry.sh tools/check_benchmark_schedule.py
  fi
fi

NATIVE_BUILD_VALUES=$(bash tools/native_build_info.sh runtime "${BENCHMARK_PREFIX}")
eval "${NATIVE_BUILD_VALUES}"

# Native training reads real shards directly. The generated corpora and
# reference arrays belong to the legacy diagnostic path, not the native ELF.
if [ "${NATIVE_EMBEDDINGS:-0}" != "1" ]; then
  echo "Generating D24 microbatch corpus..."
  BENCHMARK_PREFIX="${BENCHMARK_PREFIX}" ./.venv/bin/python tools/gen_d24_microbatch_materialization.py
fi

nasm_retry() {
  local output="$1"
  shift
  local attempt
  for attempt in 1 2 3; do
    if nasm -Iasm/ -f elf64 "$@" -o "$output"; then
      return 0
    fi
    echo "nasm failed for $* (attempt ${attempt}/3)"
    sleep 1
  done
  return 1
}

echo "Building ${BENCHMARK_PREFIX} runtime plan skeleton..."
nasm_retry build/sys.o asm/sys.asm
nasm_retry build/cuda.o asm/cuda.asm ${CUDA_ASM_DEFINES:-}
nasm_retry "${RUNTIME_OBJ}" \
  -DBENCHMARK_PREFIX="${BENCHMARK_PREFIX}" \
  -DD24_LAYER_COUNT="${D24_LAYER_COUNT}" \
  -DD24_BATCH_SIZE="${D24_BATCH_SIZE}" \
  -DD24_SEQ_LEN="${D24_SEQ_LEN}" \
  -DD24_HIDDEN_DIM="${D24_HIDDEN_DIM}" \
  -DD24_HEAD_DIM="${D24_HEAD_DIM}" \
  -DD24_VOCAB_SIZE="${D24_VOCAB_SIZE}" \
  -DLM_HEAD_BOUND_VOCAB="${LM_HEAD_BOUND_VOCAB}" \
  -DTOPOLOGY_ROWS="${TOPOLOGY_ROWS}" \
  -DACTIVATION_WORKSPACE_PLAN_ROWS="${ACTIVATION_WORKSPACE_PLAN_ROWS}" \
  -DLAYER_PARAM_INDEX_ROWS="${LAYER_PARAM_INDEX_ROWS}" \
  -DALL_LAYER_FORWARD_PLAN_ROWS="${ALL_LAYER_FORWARD_PLAN_ROWS}" \
  -DFORWARD_RESIDENCY_ROWS="${FORWARD_RESIDENCY_ROWS}" \
  -DPARAMETER_STAGE_PLAN_ROWS="${PARAMETER_STAGE_PLAN_ROWS}" \
  -DFRONTIER_PARAMETER_STREAM_ROWS="${FRONTIER_PARAMETER_STREAM_ROWS}" \
  -DMICRO_TOKEN_COUNT_VALUE="${MICRO_TOKEN_COUNT_VALUE}" \
  -DMICRO_SMOKE_ROW="${MICRO_SMOKE_ROW}" \
  -DD24_BOUNDED_TOKEN_ROWS="${D24_BOUNDED_TOKEN_ROWS}" \
  -DD24_FRONTIER_SEED_FROM_MICROBATCH="${D24_FRONTIER_SEED_FROM_MICROBATCH}" \
  -DD24_FORWARD_BF16="${D24_FORWARD_BF16}" \
  -DD24_FRONTIER_BF16="${D24_FRONTIER_BF16}" \
  -DD24_INRUNTIME_REDUCE="${D24_INRUNTIME_REDUCE}" \
  "${FUSE_DEFINES[@]}" \
  "${RUNTIME_SRC}"
if [ "${FUSE_MUON_BUILD}" = "1" ]; then
  cp "${RUNTIME_OBJ}" build/test_d24_runtime_plan_skeleton_fusemuon.o
  echo "Produced build/test_d24_runtime_plan_skeleton_fusemuon.o for fuse link (FUSE_MUON)."
  exit 0
fi
ld build/sys.o build/cuda.o "${RUNTIME_OBJ}" -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o "${RUNTIME_BIN}"

echo "Running ${BENCHMARK_PREFIX} runtime plan skeleton..."
write_runtime_manifest
clear_stale_outputs
"${RUNTIME_BIN}"

check_outputs
