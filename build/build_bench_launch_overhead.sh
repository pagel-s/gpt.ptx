#!/bin/bash
set -e
cd "$(dirname "$0")/.."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/bench_launch_overhead.asm -o build/bench_launch_overhead.o
ld build/sys.o build/cuda.o build/bench_launch_overhead.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/bench_launch_overhead
./build/bench_launch_overhead
