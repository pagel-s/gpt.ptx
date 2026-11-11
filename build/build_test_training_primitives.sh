#!/bin/bash
set -e

echo "Generating training golden vectors..."
./.venv/bin/python tools/gen_training_golden.py

echo "Building training primitive test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_training_primitives.asm -o build/test_training_primitives.o
ld build/sys.o build/cuda.o build/test_training_primitives.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_training_primitives

echo "Running training primitive test..."
rm -f tests/training/*_gpu.bin
./build/test_training_primitives

echo "Checking outputs..."
./.venv/bin/python tools/diff_tensors.py tests/training/ce_grad_ref.bin tests/training/ce_grad_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/sgd_updated_ref.bin tests/training/sgd_updated_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_params_ref.bin tests/training/adamw_params_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_m_ref.bin tests/training/adamw_m_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_v_ref.bin tests/training/adamw_v_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_params_step2_ref.bin tests/training/adamw_params_step2_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_m_step2_ref.bin tests/training/adamw_m_step2_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_v_step2_ref.bin tests/training/adamw_v_step2_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_params_step3_ref.bin tests/training/adamw_params_step3_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_m_step3_ref.bin tests/training/adamw_m_step3_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/adamw_v_step3_ref.bin tests/training/adamw_v_step3_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/emb_dw_tok_ref.bin tests/training/emb_dw_tok_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/emb_dw_pos_ref.bin tests/training/emb_dw_pos_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/matmul_dA_ref.bin tests/training/matmul_dA_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/matmul_dB_ref.bin tests/training/matmul_dB_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/matmul_transb_dA_ref.bin tests/training/matmul_transb_dA_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/matmul_transb_dB_ref.bin tests/training/matmul_transb_dB_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/rowwise_bias_grad_ref.bin tests/training/rowwise_bias_grad_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/gelu_dx_ref.bin tests/training/gelu_dx_gpu.bin 2e-3
./.venv/bin/python tools/diff_tensors.py tests/training/ln_dx_ref.bin tests/training/ln_dx_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/ln_dw_ref.bin tests/training/ln_dw_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/training/ln_db_ref.bin tests/training/ln_db_gpu.bin

echo "Training primitive tests passed."
