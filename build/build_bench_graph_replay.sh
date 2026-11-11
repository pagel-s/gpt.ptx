#!/bin/bash
set -e
cd "$(dirname "$0")/.."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/bench_graph_replay.asm -o build/bench_graph_replay.o
ld build/sys.o build/cuda.o build/bench_graph_replay.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/bench_graph_replay
./build/bench_graph_replay
