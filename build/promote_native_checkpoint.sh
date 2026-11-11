#!/usr/bin/env bash
# Promote native optimizer checkpoints and select them for inference, without Python.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help || $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: bash build/promote_native_checkpoint.sh PROFILE SUFFIX STEP [INPUT_SUFFIX]"
  echo "Requires completed native AdamW/Muon checkpoints and an offline-prepared model."
  echo "Writes suffixed parameter/seed snapshots and both active and suffixed runtime manifests."
  [[ ${1:-} == --help ]] && exit 0
  exit 2
fi
profile=$1
suffix=$2
step=$3
input_suffix=${4:-}
[[ $profile =~ ^[a-zA-Z0-9_]+$ && $suffix =~ ^[a-zA-Z0-9_]+$ && ${#suffix} -lt 64 ]] || {
  echo "profile/suffix must contain only letters, digits, or underscores (suffix <64 bytes)" >&2; exit 2;
}
[[ -z $input_suffix || $input_suffix =~ ^[a-zA-Z0-9_]+$ ]] || { echo "invalid input suffix" >&2; exit 2; }
[[ $step =~ ^[1-9][0-9]*$ && ${#step} -le 18 ]] || { echo "step must be a positive integer" >&2; exit 2; }
if [[ -n ${NASM:-} ]]; then export PATH="$(dirname "$(command -v "$NASM")"):$PATH"; fi
mkdir -p build tests/benchmark_schedule
exec 8>tests/benchmark_schedule/.native_runtime.lock
flock 8

base=tests/benchmark_schedule/${profile}
if [[ -e ${base}_runtime_manifest_${suffix}.bin ]]; then
  echo "inference snapshot $suffix already exists; choose a new suffix" >&2
  exit 2
fi
depth=$(awk -F= '$1=="depth" {print $2; found=1; exit} END {if(!found) exit 1}' "${base}_schedule_fields.txt")
source=${base}_frontier_parameter_source_f32.bin
stream=${base}_frontier_parameter_stream_i64.bin
if [[ -n $input_suffix ]]; then
  source=${base}_frontier_parameter_source_${input_suffix}_f32.bin
  stream=${base}_frontier_parameter_stream_${input_suffix}_i64.bin
fi
adamw=tests/benchmark_schedule/d24_adamw_optimizer_checkpoint_f32.bin
muon=tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin
for file in "$source" "$stream" "${base}_muon_matrix_plan_i64.bin" "$muon" \
  "${base}_adamw_plan_i64.bin" "$adamw" "${base}_layer_forward_plan_i64.bin"; do
  [[ -f $file ]] || { echo "missing promotion input: $file" >&2; exit 1; }
done

# Freeze the value-embedding tables: inference must keep the selected checkpoint
# even when a later training run overwrites the shared optimizer output path.
snapshot=${base}_adamw_checkpoint_${suffix}_f32.bin
scratch=$(mktemp "${snapshot}.tmp.XXXXXX")
promotion_manifest=tests/benchmark_schedule/d24_frontier_promotion_manifest.bin
saved_manifest=$(mktemp -d build/.native-promotion.XXXXXX)
had_manifest=0
if [[ -e $promotion_manifest ]]; then
  cp "$promotion_manifest" "$saved_manifest/manifest.bin"
  had_manifest=1
fi
cleanup() {
  local status=$?
  if (( had_manifest )); then
    mv "$saved_manifest/manifest.bin" "$promotion_manifest"
  else
    rm -f "$promotion_manifest"
  fi
  rm -f "$scratch"
  rmdir "$saved_manifest"
  return "$status"
}
trap cleanup EXIT
cp --reflink=auto --sparse=always "$adamw" "$scratch"

bash build/build_native_manifest.sh
bash build/build_d24_frontier_promotion.sh
entries=(
  "$source" "$stream" "${base}_muon_matrix_plan_i64.bin" "$muon"
  "${base}_frontier_parameter_source_${suffix}_f32.bin"
  "${base}_frontier_parameter_stream_${suffix}_i64.bin"
  "${base}_adamw_plan_i64.bin" "$scratch" "${base}_layer_forward_plan_i64.bin" ""
  "${base}_wte_seed_${suffix}_f32.bin" "${base}_lm_head_seed_${suffix}_f32.bin"
  "${base}_resid_lambda_seed_${suffix}_f32.bin" "${base}_x0_lambda_seed_${suffix}_f32.bin" ""
  "${base}_train_state_i64.bin" "${base}_dataloader_cursor_i64.bin"
)
./build/native_manifest promotion "$promotion_manifest" \
  "$depth" "$step" "$suffix" "${entries[@]}"
./build/test_d24_frontier_promotion

lookup=${base}_value_embed_lookup_${suffix}_i64.bin
./build/native_manifest lookup "$lookup" "${base}_adamw_plan_i64.bin" "${base}_layer_forward_plan_i64.bin"
mv "$scratch" "$snapshot"
manifest=${base}_runtime_manifest_${suffix}.bin
./build/native_manifest runtime "$manifest" "$depth" \
  "${entries[5]}" "${entries[4]}" "${entries[10]}" "${entries[11]}" \
  "${entries[12]}" "${entries[13]}" "" "$snapshot" "$lookup"
cp "$manifest" "${base}_runtime_manifest.bin"
echo "Promoted $profile at step $step to $suffix (no Python)."
echo "Runtime manifest: $manifest"
echo "Frozen AdamW tables: $snapshot"
