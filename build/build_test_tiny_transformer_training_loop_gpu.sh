#!/bin/bash
set -e

echo "Generating tiny transformer training-loop vectors..."
./.venv/bin/python tools/gen_tiny_transformer_training_loop.py

echo "Building tiny transformer training-loop GPU test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_tiny_transformer_training_loop.asm -o build/test_tiny_transformer_training_loop.o
ld build/sys.o build/cuda.o build/test_tiny_transformer_training_loop.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_tiny_transformer_training_loop

echo "Running tiny transformer training-loop GPU test..."
./build/test_tiny_transformer_training_loop

echo "Checking tiny transformer training-loop GPU outputs..."
./.venv/bin/python tools/check_tiny_transformer_training_loop_gpu.py

echo "Checking tiny transformer packed checkpoint..."
./.venv/bin/python tools/check_tiny_transformer_checkpoint.py

echo "Evaluating tiny transformer packed checkpoint..."
./.venv/bin/python tools/check_tiny_transformer_checkpoint_eval.py

echo "Running standalone tiny transformer checkpoint eval GPU test..."
nasm -Iasm/ -f elf64 tests/test_tiny_transformer_checkpoint_eval.asm -o build/test_tiny_transformer_checkpoint_eval.o
ld build/sys.o build/cuda.o build/test_tiny_transformer_checkpoint_eval.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_tiny_transformer_checkpoint_eval
./build/test_tiny_transformer_checkpoint_eval
./.venv/bin/python tools/check_tiny_transformer_checkpoint_eval_gpu.py

echo "Writing nanochat-style loop summary..."
./.venv/bin/python tools/write_nanochat_loop_summary.py

echo "Checking nanochat-style loop summary..."
./.venv/bin/python tools/check_nanochat_loop_summary.py

echo "Tiny transformer training-loop GPU test passed."
