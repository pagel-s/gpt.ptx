#!/bin/bash
set -e

echo "Generating batched attention forward vectors..."
./.venv/bin/python tools/gen_batched_attention_forward.py

echo "Building batched attention forward GPU test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_batched_attention_forward.asm -o build/test_batched_attention_forward.o
ld build/sys.o build/cuda.o build/test_batched_attention_forward.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_batched_attention_forward

echo "Running batched attention forward GPU test..."
./build/test_batched_attention_forward

echo "Checking batched attention forward GPU outputs..."
./.venv/bin/python tools/check_batched_attention_forward.py
