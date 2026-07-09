#!/bin/bash
set -e

# Hard rule: every kernel is hand-written PTX. No CUDA C, no nvcc, no libraries.
offenders=$(git ls-files '*.cu' '*.cuh' 2>/dev/null || true)
if [ -n "$offenders" ]; then
  echo "FAIL: CUDA source in the tree; kernels must be hand-written PTX:" >&2
  echo "$offenders" >&2
  exit 1
fi

echo "Generating assembly test harness..."
python3 tools/gen_test_asm.py

echo "Compiling test_all_ptx..."
nasm -Iasm/ -f elf64 tests/test_all_ptx.asm -o build/test_all_ptx.o
ld build/sys.o build/cuda.o build/test_all_ptx.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_all_ptx

echo "Running test_all_ptx..."
./build/test_all_ptx

echo "Checking outputs..."
source .venv/bin/activate
declare -a kernels=("scalar_mul" "rowwise_add" "reduce_sum" "matmul" "tiled_matmul" "muon_gram_tall" "muon_gram_wide" "layernorm" "softmax" "gelu" "residual_add" "emb" "qkv_split_out_0" "qkv_split_out_1" "qkv_split_out_2" "bmm_qk_trans" "causal_mask_scale" "bmm_sv" "transpose_out")

for k in "${kernels[@]}"; do
    if [ "$k" = "matmul" ]; then
        # Actually my gen output name is naive_matmul but file is matmul
        out="tests/golden/matmul_out.bin"
        if [ ! -f "$out" ]; then out="tests/golden/matmul_C.bin"; fi
        gpu="tests/golden/matmul_gpu.bin"
    elif [[ "$k" == qkv_split_out_* ]]; then
        if [ "$k" == "qkv_split_out_0" ]; then out="tests/golden/Q_out.bin"; fi
        if [ "$k" == "qkv_split_out_1" ]; then out="tests/golden/K_out.bin"; fi
        if [ "$k" == "qkv_split_out_2" ]; then out="tests/golden/V_out.bin"; fi
        gpu="tests/golden/${k}.bin"
    elif [ "$k" = "bmm_qk_trans" ]; then
        out="tests/golden/scores_out.bin"
        gpu="tests/golden/bmm_qk_trans_gpu.bin"
    elif [ "$k" = "causal_mask_scale" ]; then
        out="tests/golden/masked_scores_out.bin"
        gpu="tests/golden/causal_mask_scale_gpu.bin"
    elif [ "$k" = "bmm_sv" ]; then
        out="tests/golden/attn_out.bin"
        gpu="tests/golden/bmm_sv_gpu.bin"
    elif [ "$k" = "transpose_out" ]; then
        out="tests/golden/final_out.bin"
        gpu="tests/golden/transpose_out_gpu.bin"
    else
        out="tests/golden/${k}_out.bin"
        if [ ! -f "$out" ]; then out="tests/golden/${k}_C.bin"; fi
        gpu="tests/golden/${k}_gpu.bin"
    fi
    echo "Diffing ${k}..."
    python3 tools/diff_tensors.py "$out" "$gpu"
done
echo "All PTX kernels passed!"
