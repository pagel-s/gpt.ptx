#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${NASM:-nasm}" -Iasm/ -f elf64 tests/test_finite.asm -o build/test_finite.o
"${LD:-ld}" build/test_finite.o -o build/test_finite
./build/test_finite
echo 'FINITE GUARDS VERIFIED: loss signs, NaN/Inf, trace bounds and logits.'
