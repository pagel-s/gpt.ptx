#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-./.venv/bin/python}
NASM=${NASM:-nasm}
mkdir -p build

# Tensor-core (wmma) bf16 matmul correctness checks.
# The kernel requires PTX .target sm_80+ (HMMA); the RTX 4080 is sm_89.

echo "Generating wmma matmul fixture..."
"$PYTHON" tools/verify_mma.py prepare

echo "Assembling..."
"$NASM" -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
"$NASM" -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
"$NASM" -Iasm/ -f elf64 tests/test_mma_matmul.asm -o build/test_mma_matmul.o
ld -z noexecstack build/sys.o build/cuda.o build/test_mma_matmul.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_mma_matmul
echo "Running wmma matmul correctness check..."
rm -f tests/golden/mma{,_strip,_tiled,_bwd_a,_bwd_a_tiled,_bwd_b,_bwd_b_tiled}_gpu.bin
./build/test_mma_matmul
"$PYTHON" tools/verify_mma.py check

echo "wmma tensor-core matmul test passed."
