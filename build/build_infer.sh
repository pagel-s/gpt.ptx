#!/bin/bash
set -e

echo "Building infer..."
./.venv/bin/python tools/gen_tiny_infer_runtime.py
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 asm/tensor.asm -o build/tensor.o
nasm -Iasm/ -f elf64 asm/infer.asm -o build/infer.o
ld build/sys.o build/cuda.o build/tensor.o build/infer.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/infer

echo "Built build/infer"
