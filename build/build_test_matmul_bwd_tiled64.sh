#!/bin/bash
set -e

# matmul_transb_backward_a/b_tiled64: bit-exact against the scalar kernels
# (device-to-host memcmp inside the test), plus a throughput comparison at an
# LM-head shape.

echo "Generating backward matmul fixture..."
./.venv/bin/python tools/gen_matmul_bwd_tiled_fixture.py

echo "Assembling..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_matmul_bwd_tiled64.asm -o build/test_matmul_bwd_tiled64.o
ld build/sys.o build/cuda.o build/test_matmul_bwd_tiled64.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_matmul_bwd_tiled64

echo "Running..."
./build/test_matmul_bwd_tiled64

echo "matmul_transb_backward tiled64 test passed."
