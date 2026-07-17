#!/bin/bash
# Build the standalone inter-process GPU all-reduce primitive test.
set -e
cd "$(dirname "$0")/.."
mkdir -p build
nasm -Iasm/ -f elf64 asm/sys.asm            -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm           -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_allreduce.asm -o build/test_allreduce.o
ld build/sys.o build/cuda.o build/test_allreduce.o \
   -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_allreduce
echo "built build/test_allreduce"
