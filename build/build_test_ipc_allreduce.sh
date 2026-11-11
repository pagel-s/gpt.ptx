#!/bin/bash
# Build the standalone CUDA IPC P2P all-reduce de-risk test.
set -e
cd "$(dirname "$0")/.."
mkdir -p build
nasm -Iasm/ -f elf64 asm/sys.asm              -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm             -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_ipc_allreduce.asm -o build/test_ipc_allreduce.o
ld build/sys.o build/cuda.o build/test_ipc_allreduce.o \
   -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_ipc_allreduce
echo "built build/test_ipc_allreduce"
