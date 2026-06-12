#!/bin/bash
set -e

echo "Generating token batch vectors..."
./.venv/bin/python tools/gen_token_batch_reader.py

echo "Building GPU token batch test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_token_batch_gpu.asm -o build/test_token_batch_gpu.o
ld build/sys.o build/cuda.o build/test_token_batch_gpu.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_token_batch_gpu

echo "Running GPU token batch test..."
./build/test_token_batch_gpu

echo "Checking GPU token batch outputs..."
./.venv/bin/python tools/check_token_batch_gpu.py

echo "GPU token batch tests passed."
