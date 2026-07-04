#!/bin/bash
set -e

echo "Generating benchmark schedule manifests..."
bash build/py_retry.sh tools/gen_benchmark_schedule.py

echo "Checking benchmark schedule manifests..."
bash build/py_retry.sh tools/check_benchmark_schedule.py

echo "Generating D24 microbatch materialization vectors..."
./.venv/bin/python tools/gen_d24_microbatch_materialization.py

echo "Building D24 microbatch materialization test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_d24_microbatch_materialization.asm -o build/test_d24_microbatch_materialization.o
ld build/sys.o build/cuda.o build/test_d24_microbatch_materialization.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_d24_microbatch_materialization

echo "Running D24 microbatch materialization test..."
./build/test_d24_microbatch_materialization

echo "Checking D24 microbatch materialization outputs..."
./.venv/bin/python tools/check_d24_microbatch_materialization.py

echo "D24 microbatch materialization test passed."
