#!/usr/bin/env bash
# Promote optimizer checkpoints and select them for inference.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help || $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: bash build/promote.sh PROFILE SUFFIX STEP [INPUT_SUFFIX]"
  echo "Requires completed AdamW/Muon checkpoints and an offline-prepared model."
  echo "Writes suffixed parameter/seed snapshots and both active and suffixed runtime manifests."
  [[ ${1:-} == --help ]] && exit 0
  exit 2
fi
profile=$1
suffix=$2
step=$3
input_suffix=${4:-}
[[ $profile =~ ^[a-zA-Z0-9_]+$ && ${#profile} -lt 256 && $suffix =~ ^[a-zA-Z0-9_]+$ && ${#suffix} -lt 64 ]] || {
  echo "profile/suffix must contain only letters, digits, or underscores (suffix <64 bytes)" >&2; exit 2;
}
[[ -z $input_suffix || $input_suffix =~ ^[a-zA-Z0-9_]+$ ]] || { echo "invalid input suffix" >&2; exit 2; }
[[ $step =~ ^[1-9][0-9]*$ && ${#step} -le 18 ]] || { echo "step must be a positive integer" >&2; exit 2; }
if [[ -n ${NASM:-} ]]; then export PATH="$(dirname "$(command -v "$NASM")"):$PATH"; fi
mkdir -p build tests/benchmark_schedule
exec 8>tests/benchmark_schedule/.runtime.lock
flock 8

base=tests/benchmark_schedule/${profile}
if [[ -e ${base}_runtime_manifest_${suffix}.bin ]]; then
  echo "inference snapshot $suffix already exists; choose a new suffix" >&2
  exit 2
fi
depth=$(awk -F= '$1=="depth" {print $2; found=1; exit} END {if(!found) exit 1}' "${base}_schedule_fields.txt")
receipt=tests/benchmark_schedule/d24_checkpoint_receipt.bin
if [[ ! -f $receipt || $(stat -c %s "$receipt") != 312 ]]; then
  echo "missing or malformed checkpoint receipt; complete a training run first" >&2
  exit 1
fi
if [[ $(dd if="$receipt" bs=1 count=8 status=none) != BMCNAT01 ]]; then
  echo "invalid checkpoint receipt magic" >&2; exit 1
fi
receipt_step=$(od -An -v -tu8 -j8 -N8 "$receipt" | tr -d '[:space:]')
if [[ $receipt_step != "$step" ]] || ! cmp -s \
  <(dd if="$receipt" bs=1 skip=16 count=256 status=none) \
  <(printf '%s' "$profile"; head -c "$((256 - ${#profile}))" /dev/zero); then
  echo "checkpoint receipt does not match requested profile=$profile step=$step" >&2
  exit 1
fi
read -r receipt_depth receipt_dim receipt_head receipt_vocab receipt_rows < \
  <(od -An -v -tu8 -w40 -j272 -N40 "$receipt")
schedule_field() {
  awk -F= -v key="$1" '$1==key {print $2; found=1; exit} END {if(!found) exit 1}' "${base}_schedule_fields.txt"
}
if [[ $receipt_depth != "$depth" || $receipt_dim != "$(schedule_field model_dim)" || \
      $receipt_head != "$(schedule_field head_dim)" || $receipt_vocab != "$(schedule_field vocab_size)" ]]; then
  echo "checkpoint receipt dimensions do not match prepared model" >&2; exit 1
fi
[[ $receipt_rows =~ ^[1-9][0-9]*$ ]] || { echo "invalid checkpoint context size" >&2; exit 1; }
plan_rows=$(od -An -v -tu8 -j224 -N8 "${base}_layer_forward_plan_i64.bin" | tr -d '[:space:]')
[[ $receipt_rows == "$plan_rows" ]] || { echo "checkpoint context does not match the selected plan" >&2; exit 1; }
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

# Compute checkpoint extents from the binary plans and validate exact sizes.
checkpoint_extent() {
  local plan=$1 kind=$2 fields row_bytes bytes maximum=0 count offset end i value parsed=0
  local -a row regions
  if [[ $kind == adamw ]]; then fields=13; regions=(5 7 8); else fields=15; regions=(5 6 7); fi
  row_bytes=$((fields * 8))
  bytes=$(stat -c %s "$plan")
  (( bytes > 0 && bytes % row_bytes == 0 )) || { echo "invalid $kind checkpoint plan size" >&2; return 1; }
  # Read one qword at a time: some od implementations split wide output rows
  # at their internal read boundaries. Assemble complete binary-plan records.
  row=()
  while read -r value; do
    row+=("$value")
    (( ${#row[@]} == fields )) || continue
    for i in "${regions[@]}"; do
      offset=${row[$i]}
      if [[ $kind == adamw ]]; then count=${row[9]};
      elif (( i == 7 )); then count=${row[9]}; else count=${row[8]}; fi
      [[ $offset =~ ^[0-9]+$ && $count =~ ^[1-9][0-9]*$ ]] || { echo "invalid $kind checkpoint extent" >&2; return 1; }
      (( count <= (9223372036854775807 - offset) / 4 )) || { echo "overflow in $kind checkpoint extent" >&2; return 1; }
      end=$((offset + count * 4))
      (( end <= maximum )) || maximum=$end
    done
    parsed=$((parsed + row_bytes))
    row=()
  done < <(od -An -v -td8 -w8 "$plan")
  (( parsed == bytes && ${#row[@]} == 0 )) || { echo "invalid $kind checkpoint plan row" >&2; return 1; }
  echo "$maximum"
}
adamw_extent=$(checkpoint_extent "${base}_adamw_plan_i64.bin" adamw)
muon_extent=$(checkpoint_extent "${base}_muon_matrix_plan_i64.bin" muon)
if [[ $(stat -c %s "$adamw") != "$adamw_extent" || $(stat -c %s "$muon") != "$muon_extent" ]]; then
  echo "checkpoint sizes do not exactly match the selected model plans" >&2; exit 1
fi

# Freeze the value-embedding tables: inference must keep the selected checkpoint
# even when a later training run overwrites the shared optimizer output path.
snapshot=${base}_adamw_checkpoint_${suffix}_f32.bin
scratch=$(mktemp "${snapshot}.tmp.XXXXXX")
promotion_manifest=tests/benchmark_schedule/d24_frontier_promotion_manifest.bin
saved_manifest=$(mktemp -d build/.promotion.XXXXXX)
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

bash build/build_manifest.sh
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
./build/manifest promotion "$promotion_manifest" \
  "$depth" "$step" "$suffix" "${entries[@]}"
./build/test_d24_frontier_promotion

lookup=${base}_value_embed_lookup_${suffix}_i64.bin
./build/manifest lookup "$lookup" "${base}_adamw_plan_i64.bin" "${base}_layer_forward_plan_i64.bin"
mv "$scratch" "$snapshot"
manifest=${base}_runtime_manifest_${suffix}.bin
./build/manifest runtime "$manifest" "$depth" \
  "${entries[5]}" "${entries[4]}" "${entries[10]}" "${entries[11]}" \
  "${entries[12]}" "${entries[13]}" "" "$snapshot" "$lookup"
cp "$manifest" "${base}_runtime_manifest.bin"
echo "Promoted $profile at step $step to $suffix."
echo "Runtime manifest: $manifest"
echo "Frozen AdamW tables: $snapshot"
