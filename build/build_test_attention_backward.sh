#!/bin/bash
set -e

echo "Generating attention backward vectors..."
./.venv/bin/python tools/gen_attention_backward.py

echo "Building attention backward test..."
nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tests/test_attention_backward.asm -o build/test_attention_backward.o
ld build/sys.o build/cuda.o build/test_attention_backward.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_attention_backward

echo "Running attention backward test..."
./build/test_attention_backward

echo "Checking outputs..."
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_probs_ref.bin tests/attention_backward/d_probs_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_v_ref.bin tests/attention_backward/d_v_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_masked_ref.bin tests/attention_backward/d_masked_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_scores_ref.bin tests/attention_backward/d_scores_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_q_ref.bin tests/attention_backward/d_q_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_k_ref.bin tests/attention_backward/d_k_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_attn_out_ref.bin tests/attention_backward/d_attn_out_gpu.bin
./.venv/bin/python tools/diff_tensors.py tests/attention_backward/d_qkv_ref.bin tests/attention_backward/d_qkv_gpu.bin

echo "Attention backward tests passed."
