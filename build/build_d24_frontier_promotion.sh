#!/bin/bash
set -e

# Builds the assembly frontier promotion executable. It is prefix-independent:
# all inputs/outputs arrive at runtime through the promotion manifest written
# by tools/gen_d24_frontier_promotion_manifest.py. The runnable check for this
# subsystem is `asm_tiny_cli.py nanochat-apply-step`, which runs the binary and
# verifies its outputs with tools/check_nanochat_frontier_step.py.

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_d24_frontier_promotion.asm -o build/test_d24_frontier_promotion.o
ld build/sys.o build/test_d24_frontier_promotion.o -o build/test_d24_frontier_promotion
echo "built build/test_d24_frontier_promotion"
