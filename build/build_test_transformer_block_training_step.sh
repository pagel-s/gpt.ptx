#!/bin/bash
set -e

echo "Generating transformer block training step vectors..."
./.venv/bin/python tools/gen_transformer_block_training_step.py

echo "Building transformer block training step test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_transformer_block_training_step.asm -o build/test_transformer_block_training_step.o
ld build/sys.o build/cuda.o build/test_transformer_block_training_step.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_transformer_block_training_step

echo "Running transformer block training step test..."
./build/test_transformer_block_training_step

echo "Checking transformer block training step outputs..."
./.venv/bin/python tools/check_transformer_block_training_step.py

echo "Transformer block training step test passed."
