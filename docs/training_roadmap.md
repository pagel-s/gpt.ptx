# Training and Leaderboard Roadmap

This project now has a verified tiny inference path. The next objective is a
full training reproduction that can eventually run the public Karpathy
`nanochat` Time-to-GPT-2 benchmark.

## External Target

As of 2026-05-23, the active Karpathy leaderboard target is `nanochat`, not the
older `nanoGPT` repository.

- Benchmark: Time-to-GPT-2 leaderboard.
- Capability target: exceed GPT-2 1.6B CORE score `0.256525`.
- Reported metric: training-loop wall clock time, excluding evaluation/logging.
- Reference launch: `runs/speedrun.sh` in `karpathy/nanochat`.
- Current public reference script expects an 8xH100 node and trains a depth-24
  model with fp8, then evaluates CORE, BPB, and samples.

Sources:
- https://github.com/karpathy/nanochat
- https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md
- https://github.com/karpathy/nanochat/blob/master/runs/speedrun.sh

## Local Strategy

The core runtime remains pure x86-64 assembly plus PTX. Python stays under
`tools/` for offline data export, golden vectors, and diffing.

Training will be built in small verified slices:

1. Loss and optimizer primitives.
   - softmax cross entropy gradient
   - SGD update smoke test
   - AdamW moments and update
2. Backward kernels for the existing forward kernels.
   - matmul backward
   - rowwise bias gradient
   - layernorm backward
   - GELU backward
   - attention backward
   - embedding gradient accumulation
3. Tiny-model training loop.
   - fixed batch from flat token files
   - forward loss
   - backward gradients
   - optimizer step
   - deterministic loss decrease test
   - integrated attention subpath with AdamW
   - integrated transformer block with layernorm, residuals, attention, MLP,
     classifier head, and AdamW
   - token/position embeddings plus tied output embeddings around the verified
     transformer block
4. Dataset and benchmark compatibility.
   - flat token shard reader
   - train/val split handling
   - checkpoint format for weights and optimizer state
   - benchmark log fields compatible with nanochat reporting
5. Scale-up path.
   - gradient accumulation
   - mixed precision only after FP32 correctness
   - multi-GPU/distributed work only after single-GPU FP32 training is correct

## Current Slice

The first training slice is intentionally small and verifiable:

- `softmax_cross_entropy_grad`: computes `(softmax(logits) - one_hot(target)) / rows`.
- `sgd_update`: applies `param -= lr * grad`.
- `adamw_update`: updates parameters plus first/second moment buffers with
  decoupled weight decay and bias correction.
- `embedding_backward`: accumulates token embedding gradients with atomics and
  positional embedding gradients from upstream embedding output gradients.
- `matmul_backward_a`: computes `dA = dC @ B^T`.
- `matmul_backward_b`: computes `dB = A^T @ dC`.
- `matmul_transb_backward_a`: computes `dA = dC @ B` for tied output heads
  stored as `[vocab, hidden]`.
- `matmul_transb_backward_b`: computes tied-head weight gradients.
- `rowwise_bias_grad`: computes a bias gradient by summing rows.
- `gelu_backward`: computes the tanh-approx GELU input gradient.
- `layernorm_backward_x`: computes layernorm input gradients.
- `layernorm_weight_grad`: computes layernorm weight gradients; bias gradients
  reuse `rowwise_bias_grad`.
- `tests/test_training_primitives.asm`: runs these kernels through the existing
  assembly CUDA bridge.
- `tools/gen_training_golden.py`: generates deterministic input and expected
  output tensors.

This establishes the first backward signal and parameter-update path without
introducing high-level runtime code.

## Verified Training Step

`tests/test_mlp_training_step.asm` now verifies a complete tiny MLP SGD step in
the assembly/PTX runtime:

1. `X @ W1 + b1`
2. GELU
3. `A1 @ W2 + b2`
4. softmax cross-entropy gradient
5. backprop through both linear layers and GELU
6. bias gradients
7. SGD updates to `W1`, `b1`, `W2`, and `b2`

`tools/check_mlp_training_step.py` compares updated parameters to the Python
reference and verifies that the loss decreases on the fixed batch.

## Verified Attention Training Step

`tests/test_attention_training_step.asm` now verifies an integrated causal
attention training path in the assembly/PTX runtime:

1. `X @ Wqkv + bqkv`
2. Q/K/V split
3. causal scaled dot-product attention
4. attention output projection
5. classifier head and softmax cross-entropy gradient
6. backprop through the head, projection, attention, and Q/K/V projection
7. AdamW updates to Q/K/V projection, attention projection, and head parameters

`tools/check_attention_training_step.py` compares updated parameters to the
Python reference and verifies that the loss decreases on the fixed batch.

## Verified Transformer Block Training Step

`tests/test_transformer_block_training_step.asm` now verifies a full tiny
transformer block training path in the assembly/PTX runtime:

1. layernorm before attention
2. causal self-attention with Q/K/V and output projections
3. residual gradient routing around attention
4. layernorm before the MLP
5. MLP `fc -> GELU -> projection`
6. residual gradient routing around the MLP
7. classifier head and softmax cross-entropy gradient
8. AdamW updates to layernorm, attention, MLP, and head parameters

`tools/check_transformer_block_training_step.py` compares all updated
parameters to the Python reference and verifies that the fixed-batch loss
decreases.

## Verified Tiny Transformer Training Step

`tests/test_tiny_transformer_training_step.asm` now verifies a one-block tiny
transformer training path with embeddings and tied output weights:

1. token and positional embedding lookup
2. layernorm, causal self-attention, residual routing, second layernorm, and MLP
3. tied output projection using `Wte`
4. softmax cross-entropy gradient
5. tied `Wte` gradients from both the output head and input token embedding path
6. `Wpe` gradients from the input embedding path
7. AdamW updates to embeddings, layernorms, attention, and MLP parameters

`tools/check_tiny_transformer_training_step.py` compares all updated
parameters to the Python reference and verifies that the fixed-batch loss
decreases.

Next training milestones:
- Build a tiny multi-step training loop over flat token batches that updates
  all exported weights with AdamW and logs loss.
- Add flat token-shard loading compatible with the benchmark data path.

## Verified Attention Backward Primitives

`tests/test_attention_backward.asm` now verifies the core attention backward
chain around a deterministic `H=2, T=3, D=4` causal-attention fixture:

1. `bmm_sv_backward_scores`: `d_probs = d_out @ V^T`
2. `bmm_sv_backward_v`: `dV = probs^T @ d_out`
3. `softmax_backward`
4. `causal_mask_scale_backward`
5. `bmm_qk_trans_backward_q`: `dQ = d_scores @ K`
6. `bmm_qk_trans_backward_k`: `dK = d_scores^T @ Q`
7. `transpose_out_backward`: maps `[T, H*D]` gradients back to `[H, T, D]`
8. `qkv_split_backward`: packs `dQ`, `dK`, and `dV` back into `[T, 3*H*D]`

Together with the existing embedding, matmul, layernorm, GELU, loss-gradient,
SGD, and AdamW tests, this covers the main differentiable pieces needed for a
tiny transformer block training step.
