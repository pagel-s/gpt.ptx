#!/bin/bash
set -e

echo "Generating Muon training fixtures..."
./.venv/bin/python tools/gen_muon_training_step.py

echo "Building Muon training step test..."
nasm -Iasm/ -f elf64 tests/test_muon_training_step.asm -o build/test_muon_training_step.o
ld build/sys.o build/cuda.o build/test_muon_training_step.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_muon_training_step

echo "Running Muon training step test..."
./build/test_muon_training_step

echo "Checking Muon training step outputs..."
./.venv/bin/python tools/check_muon_training_step.py
