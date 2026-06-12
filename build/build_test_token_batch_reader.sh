#!/bin/bash
set -e

echo "Generating token batch reader vectors..."
./.venv/bin/python tools/gen_token_batch_reader.py

echo "Building token batch reader test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_token_batch_reader.asm -o build/test_token_batch_reader.o
ld build/sys.o build/test_token_batch_reader.o -o build/test_token_batch_reader

echo "Running token batch reader test..."
./build/test_token_batch_reader

echo "Checking token batch reader outputs..."
./.venv/bin/python tools/check_token_batch_reader.py

echo "Token batch reader tests passed."
