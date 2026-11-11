#!/bin/bash
set -e

# matmul_transb_tiled64: bit-exact against matmul_transb, plus a throughput
# comparison at a d24 layer shape.

echo "Generating matmul fixture..."
./.venv/bin/python tools/verify_matmul.py prepare

echo "Assembling..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_matmul_tiled64.asm -o build/test_matmul_tiled64.o
ld build/sys.o build/cuda.o build/test_matmul_tiled64.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_matmul_tiled64

echo "Running..."
rm -f tests/golden/mtb64_{naive,tiled}.bin
./build/test_matmul_tiled64
./.venv/bin/python tools/verify_matmul.py check

echo "matmul_transb_tiled64 test passed."
