#!/bin/bash
set -e

echo "Generating benchmark schedule manifests..."
bash build/py_retry.sh tools/gen_benchmark_schedule.py

echo "Checking benchmark schedule manifests..."
bash build/py_retry.sh tools/check_benchmark_schedule.py

echo "Building benchmark schedule assembly test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_benchmark_schedule_manifest.asm -o build/test_benchmark_schedule_manifest.o
ld build/sys.o build/test_benchmark_schedule_manifest.o -o build/test_benchmark_schedule_manifest

echo "Running benchmark schedule assembly test..."
./build/test_benchmark_schedule_manifest

echo "Checking assembly benchmark manifest..."
bash build/py_retry.sh tools/check_benchmark_schedule.py

echo "Benchmark schedule tests passed."
