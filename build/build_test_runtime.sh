#!/bin/bash
set -e
echo "Building Phase 1 runtime..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_runtime.asm -o build/test_runtime.o
ld build/sys.o build/test_runtime.o -o build/test_runtime
echo "Running test..."
echo "TEST" > tests/test.bin
./build/test_runtime
