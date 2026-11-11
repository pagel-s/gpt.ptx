#!/bin/bash
# Pure native tests: Bash/coreutils and the syscall-only byte-token utility.
set -euo pipefail
cd "$(dirname "$0")/.."
bash build/build_native_byte_tokens.sh >/dev/null
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
BIN="$PWD/build/test_token_shards"
fail() { echo "FAIL: $*" >&2; exit 1; }
reject() { if "$@" >"$TMP/out"; then fail "accepted invalid input: $*"; fi; }
# Produce the V2 ABI independently, without relying on the manifest writer's
# own validation (so invalid shard IDs actually reach the runtime reader).
qword() {
  local v=$1 oct
  for ((j=0; j<8; j++)); do
    printf -v oct '%03o' "$((v & 255))"
    printf '%b' "\\$oct"
    v=$((v >> 8))
  done
}
manifest() {
  local output=$1 vocab=$2
  shift 2
  {
    printf D24DLMF2
    qword "$vocab"; qword 8; qword 3; qword 0; qword "$#"
    local i=0 path
    for path; do
      printf '%s' "$path"
      head -c "$((256 - ${#path}))" /dev/zero
      i=$((i + 1))
    done
    head -c "$(((16-i)*256))" /dev/zero
  } >"$output"
}
printf 'abc' >"$TMP/a.txt"
printf 'DEFGH' >"$TMP/b.txt"
./build/byte_tokens encode "$TMP/a.txt" "$TMP/a.bin"
./build/byte_tokens encode "$TMP/b.txt" "$TMP/b.bin"
manifest "$TMP/manifest" 256 "$TMP/a.bin" "$TMP/b.bin"
"$BIN" "$TMP/manifest" 2 19 >"$TMP/tokens"
./build/byte_tokens decode "$TMP/tokens" "$TMP/text"
printf 'cDEFGHabcDEFGHabcDE' >"$TMP/expected"
cmp "$TMP/expected" "$TMP/text"
# Every row offset changes the full slice, not merely a corpus-head overlay.
"$BIN" "$TMP/manifest" 10 4 >"$TMP/tokens"
./build/byte_tokens decode "$TMP/tokens" "$TMP/text"
printf cDEF >"$TMP/expected"
cmp "$TMP/expected" "$TMP/text"
"$BIN" "$TMP/manifest" 0 0 >"$TMP/empty_out"
[ ! -s "$TMP/empty_out" ]
# Many wraps, including reader chunk boundaries, independent cycle expectation.
"$BIN" "$TMP/manifest" 0 524288 >"$TMP/tokens"
./build/byte_tokens decode "$TMP/tokens" "$TMP/text"
for ((i=0; i<65536; i++)); do printf abcDEFGH; done >"$TMP/expected"
cmp "$TMP/expected" "$TMP/text"
./build/byte_tokens encode "$TMP/expected" "$TMP/large.bin"
manifest "$TMP/large_manifest" 256 "$TMP/large.bin"
"$BIN" "$TMP/large_manifest" 0 524288 >"$TMP/tokens"
./build/byte_tokens decode "$TMP/tokens" "$TMP/text"
cmp "$TMP/expected" "$TMP/text"

# Range checks are in the reader, including negative IDs.
printf '\000\001\000\000' >"$TMP/bad.bin"
manifest "$TMP/manifest" 256 "$TMP/a.bin" "$TMP/bad.bin"
reject "$BIN" "$TMP/manifest" 0 4
printf '\377\377\377\377' >"$TMP/bad.bin"
reject "$BIN" "$TMP/manifest" 3 1
printf '\001\000' >"$TMP/bad.bin"
reject "$BIN" "$TMP/manifest" 0 1
: >"$TMP/bad.bin"
reject "$BIN" "$TMP/manifest" 0 1
manifest "$TMP/manifest" 256 "$TMP/missing.bin"
reject "$BIN" "$TMP/manifest" 0 1
manifest "$TMP/manifest" 0 "$TMP/a.bin"
reject "$BIN" "$TMP/manifest" 0 1
# Reject unterminated manifest paths and incomplete/trailing manifest data.
manifest "$TMP/manifest" 256 "$TMP/a.bin"
head -c 48 "$TMP/manifest" >"$TMP/bad_manifest"
head -c 256 /dev/zero | tr '\000' x >>"$TMP/bad_manifest"
head -c 3840 /dev/zero >>"$TMP/bad_manifest"
reject "$BIN" "$TMP/bad_manifest" 0 1
head -c 4143 "$TMP/manifest" >"$TMP/bad_manifest"
reject "$BIN" "$TMP/bad_manifest" 0 1
printf x >>"$TMP/manifest"
reject "$BIN" "$TMP/manifest" 0 1
echo 'TOKEN SHARDS VERIFIED: cross-shard slices, offsets, wrap, bounded reads, strict IDs and malformed files.'
