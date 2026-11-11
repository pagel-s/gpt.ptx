#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
exec 9>build/.native_init.lock
flock 9
if [[ ! -x build/native_init || tools/native_init.asm -nt build/native_init ]]; then
  stage=$(mktemp -d build/.native-init.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  "${NASM:-nasm}" -f elf64 tools/native_init.asm -o "$stage/init.o"
  ld -z noexecstack "$stage/init.o" -o "$stage/init"
  mv "$stage/init" build/native_init
fi
