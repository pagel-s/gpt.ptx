#!/bin/bash
set -e
echo "Building Phase 2 CUDA bridge test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_cuda_bridge.asm -o build/test_cuda_bridge.o
ld build/sys.o build/cuda.o build/test_cuda_bridge.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_cuda_bridge
echo "Running test..."
./build/test_cuda_bridge
