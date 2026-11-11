#!/bin/bash
set -e
cd "$(dirname "$0")/.."
./.venv/bin/python tools/gen_flash_fixture.py
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_flash.asm -o build/test_flash.o
ld build/sys.o build/cuda.o build/test_flash.o -lcuda \
  -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_flash
./build/test_flash
./.venv/bin/python tools/check_flash.py
