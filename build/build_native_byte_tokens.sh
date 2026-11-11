#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
"${NASM:-nasm}" -f elf64 asm/native_byte_tokens.asm -o build/native_byte_tokens.o
"${LD:-ld}" build/native_byte_tokens.o -o build/byte_tokens
echo "Built build/byte_tokens (Linux x86-64 syscalls; no runtime libraries)."
