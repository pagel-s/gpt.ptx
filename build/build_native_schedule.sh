#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
exec 9>build/.native_schedule.lock
flock 9
sources=(tools/native_schedule.asm asm/schedule_{schema,layout,forward,optimizer,floats}.inc)
rebuild=0
[[ -x build/native_schedule ]] || rebuild=1
for source in "${sources[@]}"; do
  [[ -f $source ]] || { echo "missing native schedule source: $source" >&2; exit 1; }
  [[ $source -nt build/native_schedule ]] && rebuild=1
done
if (( rebuild )); then
  stage=$(mktemp -d build/.native-schedule.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  "${NASM:-nasm}" -Iasm/ -f elf64 tools/native_schedule.asm -o "$stage/schedule.o"
  ld -z noexecstack "$stage/schedule.o" -o "$stage/schedule"
  mv "$stage/schedule" build/native_schedule
fi
