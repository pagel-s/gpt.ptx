#!/bin/bash
# Build the single-process P2P bandwidth probe (cuMemcpyPeer, explicit peer access).
set -e
cd "$(dirname "$0")/.."
mkdir -p build
nasm -Iasm/ -f elf64 asm/sys.asm        -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm       -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_p2p_bw.asm -o build/test_p2p_bw.o
ld build/sys.o build/cuda.o build/test_p2p_bw.o \
   -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_p2p_bw
echo "built build/test_p2p_bw"
