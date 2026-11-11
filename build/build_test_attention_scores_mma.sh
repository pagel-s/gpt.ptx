#!/bin/bash
set -e

# attention_scores_mma: bf16 wmma QK^T with fused scale + causal/window mask.
# Not bit-exact (bf16 inputs, wmma accumulation order). The mask must match
# exactly; the finite entries are checked at the frontier bf16 tolerance.

echo "Generating attention scores fixture..."
./.venv/bin/python tools/gen_attention_scores_mma_fixture.py

echo "Assembling..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_attention_scores_mma.asm -o build/test_attention_scores_mma.o
ld build/sys.o build/cuda.o build/test_attention_scores_mma.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_attention_scores_mma

echo "Running..."
./build/test_attention_scores_mma
./.venv/bin/python tools/check_attention_scores_mma.py

echo "attention_scores_mma test passed."
