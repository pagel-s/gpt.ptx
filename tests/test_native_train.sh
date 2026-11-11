#!/usr/bin/env bash
# CPU contract test with the real native manifest/token tools and a stub GPU ELF.
set -euo pipefail
cd "$(dirname "$0")/.."
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
fixture=$temporary/repo
mkdir -p "$fixture/build" "$fixture/tests/benchmark_schedule" "$fixture/observed"
cp build/run_native_train.sh "$fixture/build/"
"${NASM:-nasm}" -f elf64 asm/native_byte_tokens.asm -o "$temporary/tokens.o"
ld -z noexecstack "$temporary/tokens.o" -o "$fixture/build/byte_tokens"
"${NASM:-nasm}" -f elf64 tools/native_manifest.asm -o "$temporary/manifest.o"
ld -z noexecstack "$temporary/manifest.o" -o "$fixture/build/native_manifest"
profile=native_byte_test
schedule=$fixture/tests/benchmark_schedule/$profile
cat >"$fixture/build/native_train_$profile.meta" <<'META'
format=baremetalchat_native_train_v1
profile=native_byte_test
vocab_size=256
actual_context_rows=8
actual_tokens_per_step=16
steps=3
real_head_training=1
real_token_embeddings=1
META
cat >"$fixture/build/native_train_$profile" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
prefix=tests/benchmark_schedule/native_byte_test
if flock -n tests/benchmark_schedule/.native_runtime.lock true; then exit 81; fi
[[ ! -e ${prefix}_generation_manifest.bin ]] || exit 82
echo invoked >>observed/invocations
cp "${prefix}_dataloader_manifest.bin" observed/loader.bin
if [[ -f ${prefix}_dataloader_cursor_i64.bin ]]; then
  cp "${prefix}_dataloader_cursor_i64.bin" observed/initial_cursor
else
  rm -f observed/initial_cursor
fi
printf advanced >"${prefix}_dataloader_cursor_i64.bin"
if [[ ${TEST_TRAIN_FAIL:-0} == 1 ]]; then exit 7; fi
echo native-step-output
STUB
chmod +x "$fixture/build/native_train_$profile"
fail() { echo "FAIL: $*" >&2; exit 1; }
qword_at() { od -An -tu8 -j"$2" -N8 "$1" | tr -d '[:space:]'; }
run_train() { (cd "$fixture" && bash build/run_native_train.sh "$profile" "$@"); }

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
[[ $(cat "$temporary/output") == native-step-output ]] || fail 'native stdout was not preserved'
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
"$fixture/build/native_manifest" dataloader "${schedule}_dataloader_manifest.bin" 512 8 16 0 "$fixture/shard1" >/dev/null
status=0
run_train >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status == 2 && $(wc -l <"$fixture/observed/invocations") == "$before" ]] || fail 'mismatched loader vocabulary accepted'
cp "$temporary/good_loader" "${schedule}_dataloader_manifest.bin"

# Native exit status reaches the caller directly (no Python supervisor).
status=0
TEST_TRAIN_FAIL=1 run_train >"$temporary/output" 2>"$temporary/log" || status=$?
[[ $status == 7 ]] || fail 'native failure status was hidden'
echo 'NATIVE TRAIN LAUNCH VERIFIED: one process, real shards, matching vocabulary, cursor resume/reset, locking and native exit status.'
