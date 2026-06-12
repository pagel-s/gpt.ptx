#!/bin/bash
set -e

echo "Generating batched attention backward vectors..."
./.venv/bin/python tools/gen_batched_attention_backward.py

echo "Building batched attention backward GPU test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_batched_attention_backward.asm -o build/test_batched_attention_backward.o
ld build/sys.o build/cuda.o build/test_batched_attention_backward.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_batched_attention_backward

echo "Running batched attention backward GPU test..."
./build/test_batched_attention_backward

echo "Checking batched attention backward GPU outputs..."
./.venv/bin/python tools/check_batched_attention_backward.py
