#!/bin/bash
set -e

echo "Generating tiny transformer training-loop vectors..."
./.venv/bin/python tools/gen_tiny_transformer_training_loop.py

echo "Building tiny transformer checkpoint eval GPU test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_tiny_transformer_checkpoint_eval.asm -o build/test_tiny_transformer_checkpoint_eval.o
ld build/sys.o build/cuda.o build/test_tiny_transformer_checkpoint_eval.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_tiny_transformer_checkpoint_eval

echo "Running tiny transformer checkpoint eval GPU test..."
./build/test_tiny_transformer_checkpoint_eval

echo "Checking tiny transformer checkpoint eval GPU outputs..."
./.venv/bin/python tools/check_tiny_transformer_checkpoint_eval_gpu.py

echo "Tiny transformer checkpoint eval GPU test passed."
