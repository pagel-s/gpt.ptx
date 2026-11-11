#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${NASM:-nasm}" -Iasm/ -f elf64 tests/test_native_finite.asm -o build/test_native_finite.o
"${LD:-ld}" build/test_native_finite.o -o build/test_native_finite
./build/test_native_finite
echo 'NATIVE FINITE GUARDS VERIFIED: loss signs, NaN/Inf, trace bounds and logits.'
