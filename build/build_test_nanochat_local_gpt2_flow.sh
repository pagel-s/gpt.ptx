#!/bin/bash
set -e

PROMPT_TEXT="${PROMPT_TEXT:-Prompt inference is bounded}"
TRAIN_TOKENS="${TRAIN_TOKENS:-examples/nanochat_local_train_gpt2_tokens.txt}"
TRAIN_TEXT="${TRAIN_TEXT:-examples/nanochat_local_train.txt}"
CTX8_PREFIX="${CTX8_PREFIX:-nanochat_4080_local_gpt2_ctx8}"
CTX32_PREFIX="${CTX32_PREFIX:-nanochat_4080_local_gpt2_ctx32}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-localreg}"
OUTPUT_SUFFIX="${OUTPUT_PREFIX}1"

echo "Checking CUDA availability..."
./.venv/bin/python tools/asm_tiny_cli.py cuda-check

echo "Preparing GPT-2 token training sample..."
./.venv/bin/python tools/asm_tiny_cli.py nanochat-tokenize-local \
  --tokenizer gpt2 \
  --text-file "${TRAIN_TEXT}" \
  --output "${TRAIN_TOKENS}" \
  --force

echo "Running checked KV-cache primitive and ctx32 frontier sidecar inference..."
./.venv/bin/python tools/asm_tiny_cli.py nanochat-kv-smoke \
  --benchmark-prefix "${CTX32_PREFIX}" \
  --tokenizer gpt2 \
  --prompt "Prompt inference is bounded to the current frontier while full context is wired." \
  --top-k 3 \
  --verbose

echo "Running one bounded GPT-2 ctx8 assembly/PTX train step..."
./.venv/bin/python tools/asm_tiny_cli.py nanochat-staged-check \
  --benchmark-prefix "${CTX8_PREFIX}" \
  --output-prefix "${OUTPUT_PREFIX}" \
  --start-step 1 \
  --steps 1 \
  --adamw-check \
  --train-token-file "${TRAIN_TOKENS}" \
  --train-token-window-stride 8 \
  --train-token-window-size 32 \
  --tokenizer gpt2 \
  --prompt "${PROMPT_TEXT}" \
  --top-k 1 \
  --skip-infer

echo "Running post-train bounded inference smoke..."
./.venv/bin/python tools/asm_tiny_cli.py nanochat-infer \
  --benchmark-prefix "${CTX8_PREFIX}" \
  --frontier-source-suffix "${OUTPUT_SUFFIX}" \
  --tokenizer gpt2 \
  --prompt "${PROMPT_TEXT}" \
  --top-k 1

echo "Running post-train bounded prompt smoke..."
printf "%s\n" "${PROMPT_TEXT}" | ./.venv/bin/python tools/asm_tiny_cli.py nanochat-prompt \
  --benchmark-prefix "${CTX8_PREFIX}" \
  --frontier-source-suffix "${OUTPUT_SUFFIX}" \
  --tokenizer gpt2 \
  --max-new-tokens 1 \
  --top-k 1

echo "Local GPT-2 nanochat assembly/PTX train/infer/prompt flow passed; frontier_source_suffix=${OUTPUT_SUFFIX}"
