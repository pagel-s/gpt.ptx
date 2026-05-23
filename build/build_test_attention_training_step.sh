#!/bin/bash
set -e

echo "Generating attention training step vectors..."
./.venv/bin/python tools/gen_attention_training_step.py

echo "Building attention training step test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_attention_training_step.asm -o build/test_attention_training_step.o
ld build/sys.o build/cuda.o build/test_attention_training_step.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_attention_training_step

echo "Running attention training step test..."
./build/test_attention_training_step

echo "Checking attention training step outputs..."
./.venv/bin/python tools/check_attention_training_step.py

echo "Attention training step test passed."
