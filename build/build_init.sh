#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
exec 9>build/.init.lock
flock 9
if [[ ! -x build/init || tools/init.asm -nt build/init ]]; then
  stage=$(mktemp -d build/.init.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  "${NASM:-nasm}" -f elf64 tools/init.asm -o "$stage/init.o"
  ld -z noexecstack "$stage/init.o" -o "$stage/init"
  mv "$stage/init" build/init
fi
