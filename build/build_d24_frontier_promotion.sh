#!/bin/bash
set -e

# Builds the assembly frontier promotion executable. It is prefix-independent:
# all inputs/outputs arrive at runtime through the promotion manifest written
# by build/native_manifest. build/promote_native_checkpoint.sh runs it;
# tests/test_native_promotion.py checks the complete CPU promotion contract.

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_d24_frontier_promotion.asm -o build/test_d24_frontier_promotion.o
ld build/sys.o build/test_d24_frontier_promotion.o -o build/test_d24_frontier_promotion
echo "built build/test_d24_frontier_promotion"
