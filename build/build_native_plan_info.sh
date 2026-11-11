#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
exec 9>build/.native_plan_info.lock
flock 9
if [[ ! -x build/native_plan_info || tools/native_plan_info.asm -nt build/native_plan_info ]]; then
  stage=$(mktemp -d build/.native-plan-info.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  "${NASM:-nasm}" -f elf64 tools/native_plan_info.asm -o "$stage/plan.o"
  ld -z noexecstack "$stage/plan.o" -o "$stage/plan"
  mv "$stage/plan" build/native_plan_info
fi
