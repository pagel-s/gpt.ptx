#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
"${NASM:-nasm}" -f elf64 asm/byte_tokens.asm -o build/tokens.o
"${LD:-ld}" build/tokens.o -o build/byte_tokens
echo "Built build/byte_tokens (Linux x86-64 syscalls; no runtime libraries)."
