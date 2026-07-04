#!/bin/bash
set -e

bash build/py_retry.sh tools/gen_benchmark_schedule.py
bash build/py_retry.sh tools/check_benchmark_schedule.py
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 tests/test_d24_backward_plan.asm -o build/test_d24_backward_plan.o
ld build/sys.o build/test_d24_backward_plan.o -o build/test_d24_backward_plan
./build/test_d24_backward_plan
./.venv/bin/python tools/check_d24_backward_plan.py
