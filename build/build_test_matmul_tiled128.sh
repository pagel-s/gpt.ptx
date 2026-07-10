#!/bin/bash
set -e

# matmul_transb_tiled128: bit-exact against matmul_transb (in-test memcmp), plus a
# throughput comparison against matmul_transb_tiled64 at a d24 layer shape.

echo "Generating matmul fixture..."
./.venv/bin/python tools/gen_matmul_tiled64_fixture.py

echo "Assembling..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_matmul_tiled128.asm -o build/test_matmul_tiled128.o
ld build/sys.o build/cuda.o build/test_matmul_tiled128.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_matmul_tiled128

echo "Running..."
./build/test_matmul_tiled128

echo "matmul_transb_tiled128 test passed."
