#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
"${NASM:-nasm}" -Iasm/ -f elf64 asm/sys.asm -o build/generation_prefix_sys.o
"${NASM:-nasm}" -Iasm/ -f elf64 asm/cuda.asm -o build/generation_prefix_cuda.o
"${NASM:-nasm}" -Iasm/ -f elf64 tests/test_generation_prefix_mask.asm -o build/test_generation_prefix_mask.o
ld -z noexecstack build/generation_prefix_sys.o build/generation_prefix_cuda.o build/test_generation_prefix_mask.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_generation_prefix_mask
if [[ ${BUILD_ONLY:-0} != 1 ]]; then ./build/test_generation_prefix_mask; fi
