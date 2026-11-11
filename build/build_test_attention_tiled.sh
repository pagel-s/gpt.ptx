#!/bin/bash
set -e

# Tiled attention kernels: bit-exact against the naive f32 kernels.

echo "Generating attention fixture..."
./.venv/bin/python tools/verify_attention.py prepare

echo "Assembling..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_attention_tiled.asm -o build/test_attention_tiled.o
ld build/sys.o build/cuda.o build/test_attention_tiled.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_attention_tiled

echo "Running..."
rm -f tests/golden/attn_tiled_{scores,value,dprobs,dq,dk,dv}_{naive,tiled}.bin
./build/test_attention_tiled
./.venv/bin/python tools/verify_attention.py check

echo "attention tiled test passed."
