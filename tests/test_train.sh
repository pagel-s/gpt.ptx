#!/usr/bin/env bash
# CPU contract test with the real native manifest/token tools and a stub GPU ELF.
set -euo pipefail
cd "$(dirname "$0")/.."
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
fixture=$temporary/repo
mkdir -p "$fixture/build" "$fixture/tests/benchmark_schedule" "$fixture/observed"
cp build/train.sh "$fixture/build/"
"${NASM:-nasm}" -f elf64 asm/byte_tokens.asm -o "$temporary/tokens.o"
ld -z noexecstack "$temporary/tokens.o" -o "$fixture/build/byte_tokens"
"${NASM:-nasm}" -f elf64 tools/manifest.asm -o "$temporary/manifest.o"
ld -z noexecstack "$temporary/manifest.o" -o "$fixture/build/manifest"
profile=test
schedule=$fixture/tests/benchmark_schedule/$profile
cat >"$fixture/build/train_$profile.meta" <<'META'
format=baremetalchat_train_v1
profile=test
vocab_size=256
actual_context_rows=8
actual_tokens_per_step=16
steps=3
real_head_training=1
real_token_embeddings=1
META
cat >"$fixture/build/train_$profile" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
prefix=tests/benchmark_schedule/test
if flock -n tests/benchmark_schedule/.runtime.lock true; then exit 81; fi
[[ ! -e ${prefix}_generation_manifest.bin ]] || exit 82
echo invoked >>observed/invocations
printf '%s\n' "$D24_TRAIN_RESUME" >observed/resume_mode
cp "${prefix}_dataloader_manifest.bin" observed/loader.bin
if [[ -f ${prefix}_dataloader_cursor_i64.bin ]]; then
  cp "${prefix}_dataloader_cursor_i64.bin" observed/initial_cursor
else
  rm -f observed/initial_cursor
fi
printf advanced >"${prefix}_dataloader_cursor_i64.bin"
if [[ ${TEST_TRAIN_FAIL:-0} == 1 ]]; then exit 7; fi
echo step-output
STUB
chmod +x "$fixture/build/train_$profile"
fail() { echo "FAIL: $*" >&2; exit 1; }
qword_at() { od -An -tu8 -j"$2" -N8 "$1" | tr -d '[:space:]'; }
run_train() { (cd "$fixture" && bash build/train.sh "$profile" "$@"); }

# No hidden synthetic fallback: a real native loader or explicit shards is required.
status=0
run_train >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status == 2 && ! -e $fixture/observed/invocations ]] || fail 'missing loader did not fail before launch'

printf abcdefgh >"$fixture/raw1"
printf ijklmnop >"$fixture/raw2"
"$fixture/build/byte_tokens" encode "$fixture/raw1" "$fixture/shard1"
"$fixture/build/byte_tokens" encode "$fixture/raw2" "$fixture/shard2"
printf stale_generation >"${schedule}_generation_manifest.bin"
run_train shard1 shard2 >"$temporary/output" 2>"$temporary/log"
[[ $(cat "$temporary/output") == step-output ]] || fail 'stdout was not preserved'
[[ $(wc -l <"$fixture/observed/invocations") == 1 ]] || fail 'training was split into multiple processes'
[[ $(qword_at "$fixture/observed/loader.bin" 8) == 256 ]] || fail 'model vocabulary differs'
[[ $(qword_at "$fixture/observed/loader.bin" 16) == 8 ]] || fail 'default window differs from actual context rows'
[[ $(qword_at "$fixture/observed/loader.bin" 24) == 16 ]] || fail 'default stride differs from actual processed tokens'
[[ $(qword_at "$fixture/observed/loader.bin" 32) == 0 ]] || fail 'default launch cursor differs'
[[ $(qword_at "$fixture/observed/loader.bin" 40) == 2 ]] || fail 'shard list was not passed intact'
[[ ! -e $fixture/observed/initial_cursor ]] || fail 'first launch unexpectedly had a saved cursor'

# Existing configuration and cursor resume without a reset or data rewrite.
printf saved_cursor >"${schedule}_dataloader_cursor_i64.bin"
cp "${schedule}_dataloader_manifest.bin" "$temporary/loader_before"
run_train >"$temporary/output" 2>"$temporary/log"
[[ $(cat "$fixture/observed/initial_cursor") == saved_cursor ]] || fail 'saved cursor was not preserved'
cmp "$temporary/loader_before" "${schedule}_dataloader_manifest.bin"
printf saved_cursor >"${schedule}_dataloader_cursor_i64.bin"
run_train shard1 shard2 >"$temporary/output" 2>"$temporary/log"
[[ $(cat "$fixture/observed/initial_cursor") == saved_cursor ]] || fail 'identical shards did not preserve cursor'

# A changed corpus must not silently reuse an unrelated saved cursor.
cp "$fixture/shard2" "$fixture/replacement_shard"
printf saved_cursor >"${schedule}_dataloader_cursor_i64.bin"
before=$(wc -l <"$fixture/observed/invocations")
status=0
run_train shard1 replacement_shard >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status == 2 ]] || fail 'changed corpus accepted with stale cursor'
[[ $(wc -l <"$fixture/observed/invocations") == "$before" ]] || fail 'changed corpus launched before reset'
[[ $(cat "${schedule}_dataloader_cursor_i64.bin") == saved_cursor ]] || fail 'rejected change altered cursor'
cmp "$temporary/loader_before" "${schedule}_dataloader_manifest.bin"

D24_DATALOADER_RESET=1 D24_DATALOADER_WINDOW=6 D24_DATALOADER_STRIDE=12 \
  D24_DATALOADER_INIT_CURSOR=4 run_train shard1 replacement_shard >"$temporary/output" 2>"$temporary/log"
[[ ! -e $fixture/observed/initial_cursor ]] || fail 'explicit reset did not remove saved cursor'
[[ $(qword_at "$fixture/observed/loader.bin" 16) == 6 && $(qword_at "$fixture/observed/loader.bin" 24) == 12 && $(qword_at "$fixture/observed/loader.bin" 32) == 4 ]] || fail 'explicit dataloader settings differ'

# Native writer rejects out-of-vocabulary input before replacing good configuration.
printf '\000\001\000\000' >"$fixture/bad_shard"
cp "${schedule}_dataloader_manifest.bin" "$temporary/good_loader"
before=$(wc -l <"$fixture/observed/invocations")
status=0
D24_DATALOADER_RESET=1 run_train bad_shard >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status != 0 && $(wc -l <"$fixture/observed/invocations") == "$before" ]] || fail 'invalid IDs reached runtime'
cmp "$temporary/good_loader" "${schedule}_dataloader_manifest.bin"

# Model/data vocab mismatch is rejected even when using an existing manifest.
"$fixture/build/manifest" dataloader "${schedule}_dataloader_manifest.bin" 512 8 16 0 "$fixture/shard1" >/dev/null
status=0
run_train >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status == 2 && $(wc -l <"$fixture/observed/invocations") == "$before" ]] || fail 'mismatched loader vocabulary accepted'
cp "$temporary/good_loader" "${schedule}_dataloader_manifest.bin"

# An older executable must never silently treat --resume as a fresh run.
# Missing metadata remains valid for ordinary fresh training, as tested above.
cp "$fixture/build/train_$profile.meta" "$temporary/old_meta"
cp "${schedule}_dataloader_cursor_i64.bin" "$temporary/cursor_before"
printf selected_generation >"${schedule}_generation_manifest.bin"
printf complete_receipt >"$fixture/tests/benchmark_schedule/d24_checkpoint_receipt.bin"
before=$(wc -l <"$fixture/observed/invocations")
for support in missing 0 2; do
  cp "$temporary/old_meta" "$fixture/build/train_$profile.meta"
  if [[ $support != missing ]]; then
    printf 'optimizer_resume=%s\n' "$support" >>"$fixture/build/train_$profile.meta"
  fi
  status=0
  run_train --resume shard1 shard2 >"$temporary/output" 2>"$temporary/log" || status=$?
  [[ $status == 2 ]] || fail 'unsupported resume capability was accepted'
  [[ $(wc -l <"$fixture/observed/invocations") == "$before" ]] || fail 'unsupported resume launched the executable'
  grep -q 'rebuild it with: bash build/build_train.sh test STEPS' "$temporary/log" || fail 'unsupported resume lacks rebuild guidance'
  cmp "$temporary/good_loader" "${schedule}_dataloader_manifest.bin"
  cmp "$temporary/cursor_before" "${schedule}_dataloader_cursor_i64.bin"
  [[ $(cat "${schedule}_generation_manifest.bin") == selected_generation ]] || fail 'unsupported resume changed inference state'
  [[ $(cat "$fixture/tests/benchmark_schedule/d24_checkpoint_receipt.bin") == complete_receipt ]] || fail 'unsupported resume changed receipt'
done
cp "$temporary/old_meta" "$fixture/build/train_$profile.meta"
printf 'optimizer_resume=1\n' >>"$fixture/build/train_$profile.meta"
rm "${schedule}_generation_manifest.bin"
run_train --resume >"$temporary/output" 2>"$temporary/log"
[[ $(cat "$fixture/observed/resume_mode") == 1 ]] || fail 'supported resume mode was not forwarded'
run_train >"$temporary/output" 2>"$temporary/log"
[[ $(cat "$fixture/observed/resume_mode") == 0 ]] || fail 'ordinary launch did not preserve fresh mode'

# The executable exit status reaches the caller directly.
status=0
TEST_TRAIN_FAIL=1 run_train >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status == 7 ]] || fail 'failure status was hidden'
echo 'TRAIN LAUNCH VERIFIED: one process, real shards, matching vocabulary, cursor resume/reset, locking, optimizer resume capability and native exit status.'
