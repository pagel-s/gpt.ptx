#!/bin/bash
# CPU-only acceptance: Bash + coreutils/binutils, no Python, CUDA, or tokenizer packages.
set -euo pipefail
cd "$(dirname "$0")/.."
bash build/build_native_byte_tokens.sh
BIN="$PWD/build/byte_tokens"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
reject() {
  local expected=$1
  shift
  local rc=0
  "$@" >"$TMP/stdout" 2>"$TMP/stderr" || rc=$?
  [ "$rc" -eq "$expected" ] || fail "expected exit $expected, got $rc: $*"
}

# Exhaustive independent expected encoding, including NUL and non-UTF-8 bytes.
for ((i=0; i<256; i++)); do
  printf -v oct '%03o' "$i"
  printf '%b' "\\$oct" >>"$TMP/bytes"
  printf '%b' "\\$oct\\000\\000\\000" >>"$TMP/expected"
  printf '%b' "\\$oct\\000\\000\\000\\000\\000\\000\\000" >>"$TMP/expected_i64"
done
"$BIN" encode "$TMP/bytes" "$TMP/tokens"
cmp "$TMP/expected" "$TMP/tokens"
"$BIN" decode "$TMP/tokens" "$TMP/roundtrip"
cmp "$TMP/bytes" "$TMP/roundtrip"
"$BIN" decode-i64 "$TMP/expected_i64" "$TMP/i64_roundtrip"
cmp "$TMP/bytes" "$TMP/i64_roundtrip"

# Several buffer boundaries, plus a non-aligned final encoder read.
for ((i=0; i<1025; i++)); do cat "$TMP/bytes"; done >"$TMP/large"
printf 'last\000byte' >>"$TMP/large"
"$BIN" encode "$TMP/large" "$TMP/large_tokens"
"$BIN" decode "$TMP/large_tokens" "$TMP/large_out"
cmp "$TMP/large" "$TMP/large_out"
[ "$(wc -c <"$TMP/large_tokens")" -eq "$((4 * $(wc -c <"$TMP/large")))" ]

# Preserve UTF-8 literally (one token per byte, including multibyte characters).
printf 'Hello, caf\303\251 \342\230\203\n' >"$TMP/utf8"
"$BIN" encode "$TMP/utf8" - | "$BIN" decode - "$TMP/utf8_out"
cmp "$TMP/utf8" "$TMP/utf8_out"

# Deliberately split int32 tokens across separate pipe reads.
{
  dd if="$TMP/tokens" bs=1 count=1 status=none
  sleep 0.02
  dd if="$TMP/tokens" bs=1 skip=1 count=2 status=none
  sleep 0.02
  dd if="$TMP/tokens" bs=1 skip=3 count=4 status=none
  sleep 0.02
  dd if="$TMP/tokens" bs=1 skip=7 status=none
} | "$BIN" decode - - >"$TMP/split_out"
cmp "$TMP/bytes" "$TMP/split_out"
{
  dd if="$TMP/expected_i64" bs=1 count=7 status=none
  sleep 0.02
  dd if="$TMP/expected_i64" bs=1 skip=7 status=none
} | "$BIN" decode-i64 - - >"$TMP/i64_split_out"
cmp "$TMP/bytes" "$TMP/i64_split_out"
cat "$TMP/large" | "$BIN" encode - - | "$BIN" decode - - >"$TMP/pipe_out"
cmp "$TMP/large" "$TMP/pipe_out"

: >"$TMP/empty"
printf 'stale data' >"$TMP/empty_out"
"$BIN" encode "$TMP/empty" "$TMP/empty_out"
[ ! -s "$TMP/empty_out" ] || fail 'empty encoding did not truncate output'
"$BIN" decode "$TMP/empty" "$TMP/empty_out"
[ ! -s "$TMP/empty_out" ] || fail 'empty decoding not empty'

# Invalid range, negative ID, and incomplete token lengths all fail closed.
printf '\000\001\000\000' >"$TMP/bad"
reject 3 "$BIN" decode "$TMP/bad" "$TMP/bad_out"
printf '\377\377\377\377' >"$TMP/bad"
reject 3 "$BIN" decode "$TMP/bad" "$TMP/bad_out"
printf '\000\000\000\000\001\000\000\000' >"$TMP/bad"
reject 3 "$BIN" decode-i64 "$TMP/bad" "$TMP/bad_out"
printf '\377\377\377\377\377\377\377\377' >"$TMP/bad"
reject 3 "$BIN" decode-i64 "$TMP/bad" "$TMP/bad_out"
for count in 1 2 3; do
  dd if="$TMP/tokens" of="$TMP/bad" bs=1 count="$count" status=none
  reject 3 "$BIN" decode "$TMP/bad" "$TMP/bad_out"
done
for count in 1 2 3 4 5 6 7; do
  dd if="$TMP/expected_i64" of="$TMP/bad" bs=1 count="$count" status=none
  reject 3 "$BIN" decode-i64 "$TMP/bad" "$TMP/bad_out"
done
# Malformed suffix after several successful buffer writes still returns failure.
cat "$TMP/large_tokens" >"$TMP/bad"
printf '\000\000\001\000' >>"$TMP/bad"
reject 3 "$BIN" decode "$TMP/bad" "$TMP/bad_out"

# Same-file protection covers literal paths, hardlinks, and symlinks before truncation.
cp "$TMP/bytes" "$TMP/same"
reject 2 "$BIN" encode "$TMP/same" "$TMP/same"
cmp "$TMP/bytes" "$TMP/same"
ln "$TMP/same" "$TMP/hardlink"
reject 2 "$BIN" decode "$TMP/same" "$TMP/hardlink"
cmp "$TMP/bytes" "$TMP/same"
ln -s "$TMP/same" "$TMP/symlink"
reject 2 "$BIN" encode "$TMP/same" "$TMP/symlink"
cmp "$TMP/bytes" "$TMP/same"

reject 1 "$BIN" encode "$TMP/missing" "$TMP/out"
reject 1 "$BIN" encode "$TMP/bytes" "$TMP/no-directory/out"
reject 1 "$BIN" encode "$TMP/bytes" /dev/full
reject 2 "$BIN"
reject 2 "$BIN" encodex "$TMP/bytes" "$TMP/out"

# A standalone ELF must have no interpreter / shared-library dependency.
if readelf -l "$BIN" | grep -q INTERP; then fail 'binary has dynamic interpreter'; fi
echo 'NATIVE BYTE TOKENIZER VERIFIED: exhaustive IDs, streaming, pipes, UTF-8 bytes, malformed input and I/O errors.'
