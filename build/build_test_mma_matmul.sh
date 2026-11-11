#!/bin/bash
set -e

# Tensor-core (wmma) bf16 matmul correctness checks.
# The kernel requires PTX .target sm_80+ (HMMA); the RTX 4080 is sm_89.

echo "Generating wmma matmul fixture..."
./.venv/bin/python tools/gen_mma_matmul_fixture.py

echo "Assembling..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_mma_matmul.asm -o build/test_mma_matmul.o
ld build/sys.o build/cuda.o build/test_mma_matmul.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_mma_matmul
echo "Running wmma matmul correctness check..."
./build/test_mma_matmul
./.venv/bin/python tools/check_mma_matmul.py

echo "wmma tensor-core matmul test passed."
