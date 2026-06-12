#!/bin/bash
set -e

echo "Generating token split reader vectors..."
./.venv/bin/python tools/gen_token_split_reader.py

echo "Building token split reader test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_token_split_reader.asm -o build/test_token_split_reader.o
ld build/sys.o build/test_token_split_reader.o -o build/test_token_split_reader

echo "Running token split reader test..."
./build/test_token_split_reader

echo "Checking token split reader outputs..."
./.venv/bin/python tools/check_token_split_reader.py

echo "Token split reader tests passed."
