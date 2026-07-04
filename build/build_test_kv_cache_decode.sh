#!/bin/bash
set -e

echo "Generating KV cache decode vectors..."
./.venv/bin/python tools/gen_kv_cache_decode.py

echo "Building KV cache decode GPU test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_kv_cache_decode.asm -o build/test_kv_cache_decode.o
ld build/sys.o build/cuda.o build/test_kv_cache_decode.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_kv_cache_decode

echo "Running KV cache decode GPU test..."
./build/test_kv_cache_decode

echo "Checking KV cache decode GPU outputs..."
./.venv/bin/python tools/check_kv_cache_decode.py
