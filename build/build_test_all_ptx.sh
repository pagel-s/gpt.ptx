#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-./.venv/bin/python}
NASM=${NASM:-nasm}
mkdir -p build tests/golden

# Hard rule: every kernel is hand-written PTX. No CUDA C, no nvcc, no libraries.
offenders=$(git ls-files '*.cu' '*.cuh' 2>/dev/null || true)
if [ -n "$offenders" ]; then
  echo "FAIL: CUDA source in the tree; kernels must be hand-written PTX:" >&2
  echo "$offenders" >&2
  exit 1
fi

echo "Generating deterministic NumPy golden fixtures..."
"$PYTHON" tools/gen_golden.py

echo "Generating assembly test harness..."
"$PYTHON" tools/gen_test_asm.py

echo "Compiling test_all_ptx..."
"$NASM" -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
"$NASM" -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
"$NASM" -Iasm/ -f elf64 tests/test_all_ptx.asm -o build/test_all_ptx.o
ld -z noexecstack build/sys.o build/cuda.o build/test_all_ptx.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/test_all_ptx

if [[ ${ALL_PTX_BUILD_ONLY:-0} == 1 ]]; then
    echo "Built build/test_all_ptx; GPU execution skipped (ALL_PTX_BUILD_ONLY=1)."
    exit 0
fi

# Remove just this harness's outputs so a missing write cannot reuse old results.
rm -f tests/golden/{scalar_mul,rowwise_add,reduce_sum,matmul,tiled_matmul,muon_gram_tall,muon_gram_wide,layernorm,softmax,gelu,residual_add,emb,bmm_qk_trans,causal_mask_scale,bmm_sv,transpose_out}_gpu.bin \
      tests/golden/qkv_split_out_{0,1,2}.bin

echo "Running test_all_ptx..."
./build/test_all_ptx

echo "Checking outputs..."
declare -a kernels=("scalar_mul" "rowwise_add" "reduce_sum" "matmul" "tiled_matmul" "muon_gram_tall" "muon_gram_wide" "layernorm" "softmax" "gelu" "residual_add" "emb" "qkv_split_out_0" "qkv_split_out_1" "qkv_split_out_2" "bmm_qk_trans" "causal_mask_scale" "bmm_sv" "transpose_out")

for k in "${kernels[@]}"; do
    if [ "$k" = "matmul" ]; then
        out="tests/golden/matmul_C.bin"
        gpu="tests/golden/matmul_gpu.bin"
    elif [ "$k" = "rowwise_add" ] || [ "$k" = "residual_add" ]; then
        out="tests/golden/${k}_C.bin"
        gpu="tests/golden/${k}_gpu.bin"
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
        gpu="tests/golden/${k}_gpu.bin"
    fi
    echo "Diffing ${k}..."
    "$PYTHON" tools/diff_tensors.py "$out" "$gpu"
done
echo "All PTX kernels passed!"
