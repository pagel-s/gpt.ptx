#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-./.venv/bin/python}
NASM=${NASM:-nasm}
mkdir -p build

echo "Generating Muon training fixtures..."
"$PYTHON" tools/verify_muon.py prepare

echo "Building Muon training step test..."
"$NASM" -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
"$NASM" -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
"$NASM" -Iasm/ -f elf64 tests/test_muon_training_step.asm -o build/test_muon_training_step.o
ld -z noexecstack build/sys.o build/cuda.o build/test_muon_training_step.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_muon_training_step

echo "Running Muon training step test..."
rm -f tests/muon_training_step/{tall,wide,square}_{param,momentum,second,update}_gpu_f32.bin
./build/test_muon_training_step

echo "Checking Muon training step outputs..."
"$PYTHON" tools/verify_muon.py check
