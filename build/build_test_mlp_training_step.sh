#!/bin/bash
set -e

echo "Generating MLP training step vectors..."
./.venv/bin/python tools/gen_mlp_training_step.py

echo "Building MLP training step test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_mlp_training_step.asm -o build/test_mlp_training_step.o
ld build/sys.o build/cuda.o build/test_mlp_training_step.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_mlp_training_step

echo "Running MLP training step test..."
./build/test_mlp_training_step

echo "Checking MLP training step outputs..."
./.venv/bin/python tools/check_mlp_training_step.py

echo "MLP training step test passed."
