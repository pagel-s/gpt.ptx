#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
exec 9>build/.plan_info.lock
flock 9
if [[ ! -x build/plan_info || tools/plan_info.asm -nt build/plan_info ]]; then
  stage=$(mktemp -d build/.plan-info.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  "${NASM:-nasm}" -f elf64 tools/plan_info.asm -o "$stage/plan.o"
  ld -z noexecstack "$stage/plan.o" -o "$stage/plan"
  mv "$stage/plan" build/plan_info
fi
