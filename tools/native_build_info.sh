#!/usr/bin/env bash
# Emit the same integer NASM build values as the old NumPy helper snippets.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?expected runtime, adamw, muon, or source-bytes}
prefix=${2:?expected profile}
[[ $prefix =~ ^[a-zA-Z0-9_]+$ ]] || { echo "invalid profile" >&2; exit 2; }
bash build/build_native_plan_info.sh
base=${NATIVE_PLAN_ROOT:-tests/benchmark_schedule}/${prefix}
tool=./build/native_plan_info
emit() { printf '%s=%s\n' "$1" "$2"; }
emit_cmd() {
  local key=$1 result
  shift
  result=$("$@") || return
  emit "$key" "$result"
}
rows() { "$tool" rows "${base}_$1_i64.bin" "$2"; }
value() { "$tool" value "${base}_$1_i64.bin" "$2" "$3" "$4"; }
uniform() { "$tool" uniform "${base}_$1_i64.bin" "$2" "$3"; }
field() {
  local result
  result=$(awk -F= -v key="$1" '$1==key {print $2; found=1; exit} END {if(!found) exit 1}' "${base}_schedule_fields.txt") || return
  [[ $result =~ ^[0-9]+$ ]] || { echo "invalid schedule integer: $1" >&2; return 1; }
  printf '%s\n' "$result"
}
case "$mode" in
  source-bytes)
    "$tool" extent "${base}_frontier_parameter_stream_i64.bin" 11 7 10
    ;;
  runtime)
    emit_cmd D24_LAYER_COUNT field depth
    emit_cmd D24_BATCH_SIZE field device_batch_size
    emit_cmd D24_SEQ_LEN field seq_len
    emit_cmd D24_HIDDEN_DIM field model_dim
    emit_cmd D24_HEAD_DIM field head_dim
    emit_cmd D24_VOCAB_SIZE field vocab_size
    emit_cmd LM_HEAD_BOUND_VOCAB field padded_vocab_size
    emit_cmd MICRO_TOKEN_COUNT_VALUE uniform microbatch_plan 12 7
    emit_cmd MICRO_SMOKE_ROW "$tool" smoke "${base}_microbatch_plan_i64.bin" 12 31
    emit_cmd TOPOLOGY_ROWS rows topology_rows 8
    emit_cmd ACTIVATION_WORKSPACE_PLAN_ROWS rows activation_workspace_plan 10
    emit_cmd LAYER_PARAM_INDEX_ROWS rows layer_param_index 21
    emit_cmd ALL_LAYER_FORWARD_PLAN_ROWS rows layer_forward_plan 131
    emit_cmd FORWARD_RESIDENCY_ROWS rows forward_residency_plan 29
    emit_cmd PARAMETER_STAGE_PLAN_ROWS rows parameter_stage_plan 15
    emit_cmd FRONTIER_PARAMETER_STREAM_ROWS rows frontier_parameter_stream 11
    emit_cmd D24_BOUNDED_TOKEN_ROWS uniform layer_forward_plan 131 28
    ;;
  adamw)
    emit_cmd ADAMW_ROWS rows adamw_plan 13
    emit_cmd ADAMW_CHUNK_ROWS rows adamw_chunk_plan 13
    emit_cmd SAMPLE_VALUES "$tool" max "${base}_adamw_chunk_plan_i64.bin" 13 6
    emit_cmd CONTRIBUTIONS rows gradient_contribution_plan 8
    emit_cmd D24_MODEL_DIM value topology_meta 22 0 1
    emit_cmd D24_VOCAB_SIZE value topology_meta 22 0 6
    emit_cmd D24_BOUNDED_TOKEN_ROWS value layer_forward_plan 131 0 28
    emit_cmd ADAMW_GRAD_ACCUM value adamw_gradient_reduction_plan 11 0 7
    emit_cmd ADAMW_WORLD_SIZE value adamw_gradient_reduction_plan 11 0 8
    ;;
  muon)
    emit_cmd PLAN_ROWS rows muon_gate_plan 15
    emit_cmd GATE_DIM0 uniform muon_gate_plan 15 10
    emit_cmd GATE_DIM1 uniform muon_gate_plan 15 11
    emit_cmd GATE_VALUES value muon_gate_plan 15 0 8
    emit_cmd FACTOR_VALUES value muon_gate_plan 15 0 9
    emit_cmd GATE_POLAR_TALL uniform muon_gate_plan 15 13
    emit_cmd GATE_VARIANCE_TALL uniform muon_gate_plan 15 14
    emit_cmd GROUP_ID uniform muon_gate_plan 15 12
    dim=$(value topology_meta 22 0 1)
    emit LARGE_DIM "$dim"
    emit MAX_DIM "$((dim * 4))"
    emit_cmd MATRIX_PLAN_ROWS rows muon_matrix_plan 15
    ;;
  *) echo "unknown build-info mode: $mode" >&2; exit 2 ;;
esac
