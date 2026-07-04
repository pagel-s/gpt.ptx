# Training and Leaderboard Roadmap

This project now has a verified tiny inference path. The next objective is a
full training reproduction that can eventually run the public Karpathy
`nanochat` Time-to-GPT-2 benchmark.

## External Target

As of 2026-06-18, the active Karpathy leaderboard target is `nanochat`, not the
older `nanoGPT` repository.

- Benchmark: Time-to-GPT-2 leaderboard.
- Capability target: exceed GPT-2 1.6B CORE score `0.256525`.
- Reported metric: training-loop wall clock time, excluding evaluation/logging.
- Reference launch: `runs/speedrun.sh` in `karpathy/nanochat`.
- Current public reference script expects an 8xH100 node and trains a depth-24
  model with fp8, then evaluates CORE, BPB, and samples.
- The local D24 architecture contract is checked against upstream master commit
  `dc54a1a3077cab11d68fac4c5d1cd5c51f5d8c7a` (2026-05-05).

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
   - deterministic validation-loss/BPB reporting for the tiny local loop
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
  decoupled weight decay and bias correction. The primitive regression script
  includes chained second and third updates with persisted moment buffers and
  t=2/t=3 bias-correction scalars.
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

## Verified Flat Token Batch Reader

`tests/test_token_batch_reader.asm` now verifies the host-side flat token shard
path needed by a real training loop:

1. read a contiguous `int32` token shard from disk with the assembly syscall
   runtime
2. materialize `steps * seq_len` input tokens from consecutive shard positions
3. materialize the matching next-token targets by shifting the shard by one
4. write both flat batch buffers for exact comparison

`tools/check_token_batch_reader.py` compares the assembly outputs to the
deterministic Python reference. This covers the data-layout contract the next
GPU training loop should consume.

`tests/test_token_split_reader.asm` verifies the next host-side dataset step:
read one combined flat `int32` dataset plus split metadata from disk, carve it
into train and validation streams, then materialize next-token input/target
batches for both splits. `tools/check_token_split_reader.py` compares the
train shard, validation shard, and all materialized batches against the shared
Python split reference.

`token_batch_shift` in `ptx/kernels.ptx` materializes the same next-token
batches directly on the GPU into flat loop-output buffers. `token_batch_current`
materializes one step into offset-zero current `tokens`/`targets` buffers, which
is the layout consumed by the existing forward/backward kernels.
`token_batch_current_offset` materializes the same current-batch layout from a
combined dataset plus a split offset, which is now the path used by the
multi-step training loop.
`tests/test_token_batch_gpu.asm` drives both kernels from the assembly CUDA
bridge and verifies all outputs against the Python references.

## Multi-Step Training Loop Reference

`tools/gen_tiny_transformer_training_loop.py` now defines the deterministic
reference contract for the first real training loop:

1. derive train and validation streams from one deterministic split `int32`
   dataset
2. run three tiny-transformer training steps with the same one-block tied-head
   model shape used by the verified training-step slice
3. keep AdamW first/second moment buffers persistent across steps
4. use step-indexed AdamW bias correction for t=1, t=2, and t=3
5. emit per-step before/after losses plus final parameters and optimizer state
6. emit deterministic validation batches, per-batch validation losses, and
   mean local BPB reference for the final weights
7. emit checkpoint metadata, a tensor/state index, and a packed final checkpoint
   reference containing weights plus AdamW first/second moments
8. emit a flat `runtime_schedule_i64.bin` manifest for loop-control fields:
   train iterations, validation steps, sequence length, vocabulary size,
   device/world batch factors, total train/eval tokens, split offsets, stream
   lengths, batch-token geometry, loss-output byte sizes, checkpoint header
   metadata, checkpoint byte length, optimizer-schedule dimensions, and kernel
   launch/workspace geometry fields for heads, head dimension, QKV width, QKV
   elements, attention rows, and core tensor element counts
9. emit a flat `optimizer_schedule_f32.bin` manifest with one row per training
   step: LR, Adam beta values, epsilon, weight decay, and Adam bias-correction
   scalars. The tiny rows are generated from explicit warmup/warmdown helper
   settings: warmup steps, warmdown iterations, LR batch scale, LR floor,
   scaled weight decay, and weight-decay floor.

`tools/check_tiny_transformer_training_loop.py` recomputes the full loop from
the split dataset and initial weights, then verifies losses, final weights, and
final moment buffers exactly. It also verifies the generated runtime and
optimizer schedules. This is the CPU reference the assembly/PTX loop must
match.

`tests/test_tiny_transformer_training_loop.asm` now runs the matching three-step
loop through the assembly CUDA bridge:

1. materialize each current `tokens`/`targets` batch on the GPU from the
   combined dataset with `token_batch_current_offset`, using manifest-provided
   train/validation split offsets
2. run the existing tiny-transformer forward/backward chain for each batch
3. keep weights and AdamW moment buffers resident across all three steps
4. use the generated per-step optimizer schedule for AdamW launch scalars
5. emit pre-update training loss for each step
6. measure training-loop wall-clock time around the repeated
   forward/backward/update work
7. run a validation forward loop after the timed training window
8. dump final weights plus first/second moment buffers for comparison
9. write a packed final checkpoint in the same indexed order as the CPU
   reference
10. validate the generated runtime schedule against split metadata, checkpoint
    metadata, batch geometry, output byte counts, optimizer-schedule dimensions,
    and shape-derived element-count relationships; use it for train/eval loop
    bounds, train/validation split offsets, token/target allocation size,
    loss-output allocation/write sizes, and optimizer-schedule checked-output
    size; emit `runtime_schedule_checked_i64.bin` for the GPU verifier
11. consume the generated optimizer schedule for every AdamW launch scalar and
    emit `optimizer_schedule_checked_f32.bin` for the GPU verifier
12. validate the generated checkpoint index order, state/tensor IDs, contiguous
    offsets, and total value count; use checkpoint-index row counts for every
    packed checkpoint chunk write, AdamW update count, final parameter/state
    dump, and embedding-position gradient reset
13. use generated launch geometry for the timed training forward/backward pass,
    post-training validation forward pass, and standalone checkpoint-eval
    forward pass: embedding, layernorm, QKV projection/split, attention kernels,
    projection, MLP, residuals, logits/loss-gradient, and their element-count
    arguments
14. use generated runtime-schedule element counts and checkpoint-index row counts
    for activation workspace, non-parameter gradient workspace, and parameter
    gradient allocation in the training loop and checkpoint-eval harness
15. use ceil-grid launch sizing for flat 1D batch, elementwise, and update
    kernels from generated runtime-schedule element counts or checkpoint-index
    row counts: batch materialization, rowwise bias adds, residual adds, GELU,
    GELU backward, and AdamW in the training loop and checkpoint-eval paths
16. tile embedding forward/backward across the hidden dimension with fixed-size
    thread blocks and generated `seq_len x ceil(model_dim / block)` launch
    geometry while preserving the older tiny launch shape used by primitive
    smoke tests
17. tile the matmul family with fixed 16x16 output blocks and generated
    `ceil(output_cols / 16) x ceil(output_rows / 16)` launch geometry in the
    training loop and checkpoint-eval paths: forward matmul, tied-output
    matmul, tied-output backward, and standard matmul backward kernels
18. tile attention split/mask/batched-matmul/transpose kernels across the
    `head_dim` or `seq_len` thread dimension with generated 3D launch geometry:
    QKV split/backward, QK scores, causal mask/scale forward/backward, SV
    forward/backward, and transpose forward/backward
19. use schedule-derived 256-thread row/column launch grids for the remaining
    naive reduction kernels in the training loop and checkpoint-eval paths:
    layernorm forward/backward row kernels, layernorm weight-gradient columns,
    softmax forward/backward rows, and softmax-cross-entropy gradient rows.
    Later reduction slices supersede the naive layernorm-forward,
    layernorm-backward-input, layernorm-weight-gradient, softmax-forward,
    softmax-backward, softmax-cross-entropy-gradient, and rowwise-bias-gradient
    paths, plus the diagnostic softmax-cross-entropy loss-recording path.
20. express the local seven-scalar AdamW optimizer rows through
    warmup/warmdown-compatible helper config while preserving the runtime ABI:
    LR, beta values, epsilon, decayed weight control, and Adam bias-correction
    scalars remain one generated row per training step.
21. replace the training-loop `rowwise_bias_grad` flat column scan with one CTA
    per output column and a shared-memory row reduction, while preserving the
    old one-thread-per-column primitive launch as a compatibility path.
22. replace softmax forward's one-thread row scan with one CTA per row and
    shared-memory max/sum reductions. The all-PTX smoke test launches one CTA
    per golden row, while the training loop and checkpoint-eval paths use
    generated attention-row counts with 256-thread CTAs.
23. replace `softmax_backward`'s one-thread row scan with one CTA per row and a
    shared-memory dot-product reduction, while preserving one-thread CTA
    compatibility for the smaller attention-step harnesses.
24. replace layernorm forward's one-thread row scans with one CTA per row and
    shared-memory mean/variance reductions. The all-PTX smoke test launches one
    CTA per golden row, while the training loop and checkpoint-eval paths use
    generated sequence-row counts with 256-thread CTAs.
25. replace `layernorm_backward_x`'s one-thread row scans with one CTA per row
    and shared-memory reductions for mean, variance, `sum(dY * W)`, and
    `sum(dY * W * centered)`, while preserving one-thread CTA compatibility for
    the smaller training-step harnesses.
26. replace `layernorm_weight_grad`'s flat column scan with one CTA per output
    column and a shared-memory row reduction, while preserving one-thread CTA
    compatibility for the smaller primitive and training-step harnesses.
27. replace `softmax_cross_entropy_grad`'s one-thread row scan with one CTA per
    row and shared-memory max/sum reductions, while preserving one-thread CTA
    compatibility for the smaller primitive and training-step harnesses.
28. replace `softmax_cross_entropy_loss`'s single-thread batch scan with one CTA
    per batch and a shared-memory row-loss reduction, while preserving the scalar
    `loss_out[step]` ABI used by training, validation, and checkpoint-eval
    harnesses.
29. move another fixed-shape slice behind the runtime manifest: training and
    checkpoint-eval dataset copies now use manifest stream lengths, and the
    training and checkpoint-eval schedule validators check split metadata,
    checkpoint metadata, tensor-count/state-count products, and shape-derived
    element-count relationships instead of rejecting every non-tiny tensor shape
    up front. The loop still explicitly requires the current
    14-tensor/3-state checkpoint topology and `world_size == 1` until
    multi-layer topology and multi-rank semantics are implemented.
30. implement a real manifest-declared gradient-accumulation slice in the tiny
    training loop: the reference now uses `grad_accum_steps = 2`, the assembly
    loop runs two sequential microbatches per optimizer iteration, PTX
    `accum_add_div_f32` averages each scratch parameter-gradient buffer into a
    separate accumulator buffer, and AdamW updates consume those accumulated
    gradients once per training iteration.
31. implement a real manifest-declared device-batch training slice in the tiny
    loop: the reference now uses `device_batch_size = 2`, and the assembly loop
    iterates two independent sequence slots per accumulation step through the
    existing single-sequence forward/backward kernels, averages all
    `device_batch_size * grad_accum_steps` parameter-gradient contributions, and
    keeps one AdamW update per optimizer iteration. This preserved causal
    attention boundaries by construction while the true batch-aware attention
    kernels were still being built.
32. add verified batched attention-forward PTX kernels for true batch-aware
    tensor layouts: `qkv_split_batch`, `bmm_qk_trans_batch`,
    `causal_mask_scale_batch`, `bmm_sv_batch`, and `transpose_out_batch` operate
    on `[batch, heads, seq, dim]` and `[batch, heads, seq, seq]` layouts with
    packed `batch * head` or `batch * seq` grid dimensions. A dedicated
    `tests/test_batched_attention_forward.asm` harness verifies `B=2` against a
    Python reference and proves attention scores/probabilities do not cross
    sample boundaries. Training-loop integration remains open.
33. add verified batched attention-backward PTX kernels for the same true
    batch-aware tensor layouts: `bmm_sv_backward_scores_batch`,
    `bmm_sv_backward_v_batch`, `causal_mask_scale_backward_batch`,
    `bmm_qk_trans_backward_q_batch`, `bmm_qk_trans_backward_k_batch`,
    `transpose_out_backward_batch`, and `qkv_split_backward_batch` operate on
    `[batch, heads, seq, dim]`, `[batch, heads, seq, seq]`, and packed
    `[batch, seq, 3 * heads * dim]` QKV gradients. A dedicated
    `tests/test_batched_attention_backward.asm` harness verifies every
    intermediate against a deterministic `B=2, T=3, H=2, D=4` Python reference.
34. wire the verified batched attention and batch-row training geometry into
    the tiny training loop: the runtime schedule now carries explicit
    `batch_*` activation/workspace counts, `token_batch_current_offset_batch`
    materializes one `device_batch_size * seq_len` microbatch at a time, and
    `embedding_batch`/`embedding_backward_batch` keep positional embeddings
    indexed by sequence slot while token embeddings span the flat device batch.
    The timed training path now runs non-attention kernels over `B*T` rows and
    uses the batched attention forward/backward kernels instead of sequential
    per-slot attention calls.
35. batch validation/eval loss recording over multiple sequences per eval step:
    the tiny reference now treats `eval_steps` as validation batches, with each
    batch containing `device_batch_size * seq_len` rows; validation writes one
    mean loss per eval batch. Both the post-training validation pass and the
    standalone checkpoint-eval harness use `token_batch_current_offset_batch`,
    `embedding_batch`, and the batched attention-forward kernels, and validate
    the same `batch_*` schedule geometry as the timed training path.
36. add a generated benchmark depth-24 topology/checkpoint manifest: the
    benchmark schedule generator now emits D24 topology metadata and tensor
    rows with stable tensor IDs, kind IDs, layer indices, optimizer groups,
    parameter offsets/counts, dimensions, checkpoint-state expansion, and
    parameter-total invariants matching the current nanochat topology. The
    Python checker verifies the generated rows against the reference, and the
    assembly manifest smoke test reads the D24 topology directly, validates
    contiguous offsets and checkpoint row/value totals, and writes a checked
    topology summary for the Python verifier.
37. expand the benchmark D24 topology into a runtime-facing `int64` checkpoint
    index: each topology row is repeated for the parameter, AdamW first-moment,
    and AdamW second-moment states with state-major checkpoint offsets, copied
    tensor metadata, and 64-bit counts/offsets because the D24 3-state
    checkpoint exceeds signed 32-bit range. The Python checker verifies the
    generated index against the topology reference, and the assembly manifest
    smoke test now reads the D24 checkpoint index, validates state-major tensor
    order, contiguous checkpoint allocation, copied dimensions/optimizer groups,
    and final checkpoint value totals.
38. migrate the actual tiny training/checkpoint runtime to that same 11-field
    `int64` checkpoint-index ABI: `tools/gen_tiny_transformer_training_loop.py`
    now emits `checkpoint_index_i64.bin` with tensor ID, state ID, topology row,
    per-state parameter offset, full checkpoint offset, count, copied tensor
    metadata, and dimensions. The training loop and standalone checkpoint-eval
    assembly harnesses read counts and checkpoint offsets from those 64-bit
    rows, validate state-major row order and contiguous checkpoint allocation,
    and the Python checkers compare the generated index against the reference.
39. make standalone checkpoint eval allocate parameter buffers from generated
    checkpoint-index rows: `tests/test_tiny_transformer_checkpoint_eval.asm`
    now loops over the parameter-state rows in `checkpoint_index_i64.bin`,
    allocates each device parameter buffer from the row count, copies from the
    row checkpoint offset in the flat checkpoint, and stores the resulting
    pointers into the contiguous parameter pointer slots. This removes the
    fixed per-tiny-tensor checkpoint-copy block from the eval harness while
    preserving the verified tiny model forward path.
40. make the training harness allocate initial parameter buffers from generated
    checkpoint-index rows: `tests/test_tiny_transformer_training_loop.asm` now
    has a host pointer table for the tiny initial parameter tensors and loops
    over `checkpoint_tensor_count` parameter-state rows to allocate each device
    parameter buffer from the row count, copy the matching host tensor, and
    store the pointer into the contiguous parameter slots used by the existing
    forward/backward path.
41. make accumulated-gradient buffers follow generated checkpoint-index rows:
    the training harness now has a zero-host pointer table and loops over
    `checkpoint_tensor_count` parameter-state rows to allocate each accumulated
    gradient buffer from the row count. `RESET_ACCUM_GRADS` uses the same row
    loop and zero-host table to clear all accumulated gradients at the start of
    each optimizer step, replacing the fixed per-tiny-tensor reset block.
42. make scratch parameter-gradient buffers follow generated checkpoint-index
    rows: the training harness now has a tensor-row to scratch-gradient pointer
    slot table and loops over `checkpoint_tensor_count` parameter-state rows to
    allocate each scratch parameter-gradient buffer from the row count and
    initialize it from the zero-host table. This replaces the fixed
    per-tiny-tensor scratch-gradient allocation block while preserving the
    existing backward kernels and accumulation calls.
43. make AdamW optimizer-state buffers follow generated checkpoint-index rows:
    the training harness now has first-moment and second-moment host pointer
    tables plus matching device pointer-slot tables, then loops over checkpoint
    state row groups 1 and 2 to allocate/copy every AdamW moment buffer from the
    generated row counts. This removes the fixed per-tiny-tensor optimizer-state
    allocation block; the following slice migrates update launches to the same
    generated row contract.
44. make AdamW update launches follow generated checkpoint-index rows: the
    training harness now loops over `checkpoint_tensor_count` parameter-state
    rows, derives parameter and accumulated-gradient pointer slots from the
    tensor row, resolves first/second moment slots from generated pointer-slot
    tables, reads the update count from the checkpoint index, and launches one
    AdamW update per generated parameter row. This removes the fixed
    per-tiny-tensor AdamW update call block.
45. make parameter-gradient accumulation launches follow generated
    checkpoint-index rows: `ACCUM_PARAM_GRADS` now loops over
    `checkpoint_tensor_count` parameter-state rows, derives the accumulated
    gradient pointer slot from the tensor row, resolves the scratch-gradient
    slot from the tensor-row pointer-slot table, reads the element count from
    the checkpoint index, and launches one `accum_add_div_f32` call per
    generated parameter row. This removes the fixed per-tiny-tensor accumulation
    call block.
46. make final parameter/state dumps follow generated checkpoint-index rows:
    this transitional slice added a state-major filename table matching the
    checkpoint index and looped over `checkpoint_index_rows` to copy each device
    parameter or AdamW moment buffer by generated row count before writing the
    verifier-facing per-tensor files. This removed the fixed per-tiny-tensor
    final dump block; item 51 supersedes this by removing the per-tensor dump
    files entirely.
47. make packed checkpoint writes follow generated checkpoint-index rows: the
    training harness now loops over `checkpoint_index_rows`, resolves the
    parameter, AdamW first-moment, or AdamW second-moment device pointer from
    the state-major row position, copies the generated row count, and writes the
    chunk to the open checkpoint file. This removes the fixed per-tiny-tensor
    checkpoint write block.
48. remove the remaining fixed CP-row constants from the tiny training loop:
    `RESET_WPE_GRAD` now finds the WPE scratch-gradient pointer slot through the
    tensor-row pointer-slot table and reads that generated checkpoint-index row
    count before resetting the buffer. With the row-driven allocation,
    accumulation, optimizer-state, update, dump, and checkpoint-write slices,
    `tests/test_tiny_transformer_training_loop.asm` no longer defines or
    consumes `CP_ROW_*` constants.
49. move tiny device pointer-slot maps into a generated manifest:
    `tools/gen_tiny_transformer_training_loop.py` now emits
    `device_slot_index_i64.bin` with parameter, accumulated-gradient,
    scratch-gradient, AdamW first-moment, and AdamW second-moment device pointer
    slots for each tensor row. The CPU checker verifies that manifest, and the
    assembly training loop consumes it for parameter allocation, accumulated
    gradient allocation/reset, scratch-gradient allocation, AdamW moment
    allocation, AdamW updates, parameter-gradient accumulation, WPE scratch
    reset, and packed checkpoint writes. This removes the hand-written
    scratch/M/V device-slot tables from the training harness.
50. move initial parameter and zero-state host data into packed generated
    blobs: the tiny generator now emits `initial_params_f32.bin` in checkpoint
    tensor order and `zero_params_f32.bin` with one parameter-state worth of
    zeros. The CPU checker verifies both blobs, and the assembly training loop
    uses checkpoint-index parameter offsets/counts to initialize parameters,
    accumulated gradients, scratch gradients, AdamW first/second moments, and
    the WPE scratch-gradient reset from those packed blobs. This removes the
    hand-written initial-parameter and zero-state host pointer tables from the
    training harness.
51. remove verifier-facing per-tensor final dump files from the training
    harness: `tests/test_tiny_transformer_training_loop.asm` now writes only the
    packed checkpoint for final weights and AdamW moments, and
    `tools/check_tiny_transformer_training_loop_gpu.py` validates each final
    parameter/moment by slicing `checkpoint_final_gpu.bin` through the generated
    checkpoint index. This removes the remaining tiny-specific final filename
    table from the assembly training loop while keeping per-tensor final-state
    diagnostics in the checker output.
52. add a generated D24 device-slot manifest beside the benchmark topology:
    `tools/gen_benchmark_schedule.py` now emits
    `nanochat_d24_speedrun_device_slot_index_i64.bin` with parameter,
    accumulated-gradient, scratch-gradient, AdamW first-moment, and AdamW
    second-moment pointer-table slots for every D24 tensor row. The Python
    checker verifies the slot layout, 8-byte alignment, and uniqueness, while
    the assembly benchmark manifest smoke test reads the slot rows directly,
    validates the derived offsets, and writes a compact checked summary.
53. add a generated D24 persistent allocation plan:
    `tools/gen_benchmark_schedule.py` now emits
    `nanochat_d24_speedrun_allocation_plan_i64.bin` with one row for each
    parameter, accumulated-gradient, scratch-gradient, AdamW first-moment, and
    AdamW second-moment persistent buffer. Each row combines tensor ID, buffer
    kind, topology row, checkpoint state when applicable, device pointer slot,
    parameter offset, checkpoint offset when applicable, element count, byte
    count, and copied tensor metadata. The Python checker verifies the plan
    against topology/checkpoint/slot references, and the assembly smoke test
    recomputes the same allocation invariants from the raw D24 manifests.
54. make the real tiny training runtime consume the allocation-plan ABI:
    `tools/gen_tiny_transformer_training_loop.py` now emits
    `allocation_plan_i64.bin` with the same 14-field row shape as the D24
    benchmark contract, and `tests/test_tiny_transformer_training_loop.asm`
    uses those rows for persistent parameter, accumulated-gradient,
    scratch-gradient, AdamW first-moment, and AdamW second-moment allocation.
    The CPU checker verifies the tiny allocation plan against checkpoint and
    device-slot manifests, and the GPU training-loop gate verifies the assembly
    runtime still trains, validates, writes the packed checkpoint, evaluates
    that checkpoint, and emits the nanochat-style summary through this
    allocation path.
55. add a generated D24 layer-parameter index for multi-layer addressing:
    `tools/gen_benchmark_schedule.py` now emits
    `nanochat_d24_speedrun_layer_param_index_i64.bin` with one row per
    transformer layer. Each row carries the layer index, attention window,
    value-embedding presence flag, topology rows and parameter pointer slots for
    Q/K/V/projection, optional value-embedding gate, MLP fc/proj, optional
    value-embedding table, plus `resid_lambdas` and `x0_lambdas` parameter
    offsets for that layer. The Python checker validates the row mapping
    against topology/device-slot manifests, and the assembly benchmark smoke
    test verifies the same layer addressing contract directly from the D24
    binary manifests.
56. add a generated D24 activation/workspace plan:
    `tools/gen_benchmark_schedule.py` now emits
    `nanochat_d24_speedrun_activation_workspace_plan_i64.bin` with rows for
    token/target/loss buffers, saved per-layer hidden states, and reusable
    forward/backward workspaces including QKV, attention score/probability,
    MLP, logits, and gradient scratch buffers. Each row carries buffer kind,
    scope, layer index when applicable, workspace pointer slot, element count,
    byte count, dtype, and dimensions. The Python checker validates the counts
    against the D24 schedule geometry, and the assembly benchmark smoke test
    verifies contiguous workspace slots, byte-count arithmetic, saved hidden
    rows, and key token/loss buffer sizes directly from the binary manifest.
57. add a D24 runtime-plan skeleton:
    `tests/test_d24_runtime_plan_skeleton.asm` consumes the generated D24
    persistent allocation plan, activation/workspace plan, and layer-parameter
    index as a runtime would. It populates the runtime pointer table with
    deterministic pseudo-addresses for all persistent and workspace buffers,
    verifies slot uniqueness and byte-count arithmetic, walks all 24 layer rows,
    resolves the first Q parameter pointer and final MLP projection pointer,
    and writes `d24_runtime_plan_skeleton_i64.bin` for
    `tools/check_d24_runtime_plan_skeleton.py`. This proves the assembly-side
    D24 plan consumer and pointer-table layout before the full GPU training loop
    path is introduced.
58. add a bounded real CUDA allocation/free prefix to the D24 runtime-plan
    skeleton: the harness now initializes the CUDA driver context, allocates the
    first two activation workspace buffers (`tokens` and `targets`, 262,144
    bytes total) through the assembly CUDA bridge, records their actual device
    pointers in the checked summary, frees them, and destroys the context. The
    rest of the D24 plan remains pseudo-addressed so this gate proves CUDA
    allocation plumbing without requiring the full roughly 69.9 GB D24
    residency yet.
59. expand the guarded D24 CUDA allocation skeleton to selected small buffers:
    the runtime-plan skeleton now scans the persistent allocation plan and
    activation/workspace plan under explicit caps
    (`<=4096` bytes per persistent row, `<=1048576` bytes per workspace row,
    `<=1048576` bytes total). It currently allocates/frees 85 small persistent
    rows plus 4 small workspace rows, 321,096 bytes total, records separate
    persistent/workspace counts and byte totals, and continues to pseudo-address
    the rest of the roughly 69.9 GB D24 residency plan.
60. add CUDA memory budget reporting to the D24 runtime-plan skeleton:
    the assembly CUDA bridge now wraps `cuMemGetInfo`, and the skeleton records
    CUDA free/total bytes before and after the guarded allocation/free pass. It
    also records the current residency cap, refuses to run capped allocations
    if reported free memory is below that cap, and has the Python checker
    validate the memory-budget fields alongside the allocation counts.
61. move D24 allocation caps into a generated runtime policy manifest:
    `tools/gen_benchmark_schedule.py` now emits
    `nanochat_d24_speedrun_runtime_policy_i64.bin` with policy version,
    persistent-row cap, workspace-row cap, total residency cap, cap-fit flag,
    allocation tier, and manifest row counts. The CPU assembly manifest test
    reads and validates this policy, and the CUDA D24 runtime skeleton consumes
    it for all guarded allocation thresholds and summary cap reporting instead
    of relying on duplicated cap constants.
62. add memory-budget-driven D24 allocation tiers:
    the runtime policy is now a three-row tier table: 1 MiB smoke tier, 1 GiB
    intermediate tier, and 6 GiB large-workspace tier. The D24 CUDA skeleton
    selects the largest tier whose residency cap fits the reported CUDA free
    memory, records the active tier and row caps in the checked summary, and
    uses those selected caps for real allocation/free. On the current GPU this
    selects tier 2 and allocates/frees 109 real D24 buffers totaling
    4,331,988,552 bytes: 90 selected persistent rows totaling 103,845,064 bytes
    plus 19 activation/workspace rows totaling 4,228,143,488 bytes. Tier 2 now
    permits explicitly selected persistent rows up to 64 MiB and workspace rows
    up to 1 GiB. The residency selector keeps the small probe rows plus the
    actual layer-1 `mlp.c_fc`/`mlp.c_proj` parameters and the `attn_proj`,
    `res1`, `ln2`, `fc`, `mlp_act`, `mlp_out`, and `res2` workspace rows plus
    the initial `x0`, layer-2 saved hidden, layer-2 `ln1`, and actual layer-2
    Q/K/V rows needed by the bounded forward subpath.
63. add first D24 data-movement and PTX launch probe:
    the D24 CUDA skeleton now loads `ptx/kernels.ptx`, resolves `vec_copy`,
    copies an 8-word host probe into the real D24 `tokens` workspace slot,
    launches `vec_copy` from `tokens` to the real `targets` workspace slot,
    synchronizes, copies `targets` back to host, verifies the exact words in
    assembly, and records the probe slots, byte count, launch count, and
    checksum in the checked summary. This turns the D24 runtime skeleton from
    allocation/free coverage into a real HtoD -> PTX launch -> DtoH path over
    generated D24 runtime buffers.
64. add checkpoint-index-driven D24 parameter staging probe:
    `tools/gen_benchmark_schedule.py` now emits
    `nanochat_d24_speedrun_parameter_probe_i64.bin` for the small
    `resid_lambdas` parameter slice, including topology row, parameter and
    scratch allocation rows, runtime slots, checkpoint row/offset, count, byte
    count, kind, shape, and probe element count. The CPU assembly manifest gate
    validates this probe against topology, checkpoint index, and allocation
    manifests. The D24 CUDA skeleton consumes it, verifies the checkpoint row in
    assembly, copies an 8-word host probe into the real parameter slot, launches
    `vec_copy` into the real scratch-gradient slot, copies back, verifies exact
    words, and records topology row 158, param slot 1264, scratch slot 4064,
    checkpoint offset 780142272, byte count, launch count, and checksum in the
    checked summary.
65. expand D24 checkpoint staging to a bounded parameter set:
    the generator now emits `nanochat_d24_speedrun_parameter_stage_plan_i64.bin`
    for all 17 D24 parameter tensors whose parameter and scratch buffers fit the
    persistent row cap: 12 value-embedding gate tensors plus 5 scalar tensors.
    The CPU assembly manifest gate validates every row against topology,
    checkpoint, and allocation manifests. The CUDA D24 skeleton consumes the
    stage plan, verifies each checkpoint row in assembly, copies bounded host
    probe values into each real parameter slot, copies them back, verifies exact
    words, and records 17 staged rows, 488 staged bytes, 122 staged probe
    values, topology rows 11 through 162, and the aggregate checksum in the
    checked summary.
66. wire staged parameters into a first layer-level D24 probe:
    the generator now emits `nanochat_d24_speedrun_layer_probe_i64.bin` for the
    first value-embedding layer. It binds layer-param row 1, layer index 1,
    attention window 512, value-embedding gate topology row 11, param slot 88,
    saved-hidden activation workspace row 5 and slot 7040, scratch slot 2888,
    checkpoint offset 88080384, kind 8, head count 12, gate channels 12,
    head dimension 128, 144 tile values, 32 launch threads, 5 launch blocks,
    and the bounded stage-plan row. The D24 CUDA skeleton validates the layer
    row against `layer_param_index_i64.bin`, validates the activation row
    against `activation_workspace_plan_i64.bin`, seeds one hidden row at
    head-strided offsets, writes a full 12x12 staged gate tile, launches
    `value_gate_tile_probe` from activation plus gate parameter into the
    scratch slot, copies back, verifies all 144 product words, and records
    `[1, 11, 88, 7040, 2888, 88080384, 144, 1, 2094006272, 12, 12, 128, 5, 32]`
    as the checked layer/topology/slot/count/launch/checksum/shape summary.
67. add a streamed value-embedding table-slice probe:
    the generator now emits `nanochat_d24_speedrun_value_embed_stream_i64.bin`
    for the same first value-embedding layer. It binds value-embedding topology
    row 163, non-resident param slot 1304, checkpoint/parameter offset
    780142346, vocab row 0, model width 1536, full source size 50,331,648
    values / 201,326,592 bytes, streamed tile size 144 values / 576 bytes,
    stream workspace row 29 and slot 7232, input/output tile slot 2888,
    32 launch threads, 5 launch blocks, and resident flag 0. The D24 CUDA
    skeleton validates the stream row against layer-param, topology,
    checkpoint, and activation/workspace manifests, seeds the stream workspace
    as a bounded host-provided slice, launches `value_embed_stream_probe`
    in-place over the checked 12x12 gate tile, verifies all 144 streamed
    products, and records
    `[163, 1304, 780142346, 0, 1536, 50331648, 201326592, 7232, 2888, 2888, 144, 1, 63963136, 5, 32, 0]`
    as the checked stream/topology/slot/count/launch/checksum summary.
68. accumulate the streamed value-embedding contribution into activation
    workspace:
    the value-embedding stream manifest now also binds accumulation activation
    row 5, activation slot 7040, starting token row 0, two token rows, row
    stride 1536, 288 accumulation values / 1,152 bytes, verification slot
    7232, 32 launch threads, and 9 launch blocks. The D24 CUDA skeleton
    launches `value_embed_row_accum_probe`, which maps launch indices through
    token row, head, and gate channel, scatter-adds the streamed tile from
    scratch slot 2888 into the head-strided saved-hidden activation rows, and
    writes a compact verification tile. The checked summary records
    `[5, 7040, 7232, 0, 288, 1152, 1, 64061440, 12, 12, 128, 9, 32, 2888, 2, 1536]`
    as activation-row/slot, verify slot, starting token row, values/bytes,
    launch/checksum, shape, launch geometry, source tile slot, token-row count,
    and row-stride evidence.
69. integrate the two-token value-embedding update with actual attention
    projection and residual workspace:
    the value-embedding stream manifest now also binds actual attention
    projection workspace row 40 (`attn_proj`) at slot 7320 and actual residual
    output workspace row 41 (`res1`) at slot 7328, verification slot 7232,
    288 values / 1,152 bytes,
    32 launch threads, 9 launch blocks, two token rows, and row stride 1536.
    The D24 CUDA skeleton seeds the attention projection row, launches
    `value_embed_residual_probe`, writes the combined activation plus attention
    values into the output workspace, and verifies the compact two-token tile.
    The checked summary records
    `[40, 7320, 41, 7328, 7232, 0, 288, 1152, 1, 57901056, 12, 12, 128, 9, 32, 2, 1536]`
    as attention row/slot, output row/slot, verify slot, starting token row,
    values/bytes, launch/checksum, shape, launch geometry, token-row count, and
    row-stride evidence.
70. run nanochat parameter-free RMSNorm over complete D24 residual rows:
    the value-embedding stream manifest now extends the bounded forward path
    from `res1` workspace row 41 / slot 7328 to `ln2` workspace row 42 / slot
    7336. It declares 3,072 FP32 values / 12,288 bytes across two 1,536-wide
    token rows, one 256-thread CTA per row, and epsilon bits `0x3c000000`
    (`2^-7`, the default epsilon selected by upstream BF16 RMSNorm). Generated
    seed assets initialize complete activation, attention-projection, and
    residual rows so the existing head-strided value-embedding update composes
    into a valid full residual vector. The new `rmsnorm_f32` PTX kernel performs
    a shared-memory sum-of-squares reduction and writes every normalized value.
    The checked summary records
    `[41, 7328, 42, 7336, 3072, 12288, 1, 2115391853, 256, 2, 2, 1536, 1006632960]`
    as input/output rows and slots, values/bytes, launch/checksum, launch
    geometry, row geometry, and epsilon evidence. The CPU verifier reconstructs
    the full residual and checks all 3,072 outputs; the current maximum absolute
    error is `4.76837158203125e-07`.
71. run the actual layer-1 nanochat MLP expansion and ReLU-squared activation:
    the stream manifest now binds `mlp.c_fc` topology row 12, parameter slot 96,
    checkpoint/parameter offset 88,080,528, 9,437,184 weights / 37,748,736
    bytes, input `ln2` row 42 / slot 7336, `fc` row 43 / slot 7344, and
    `mlp_act` row 44 / slot 7352. The generator emits a deterministic full-shape
    `[6144,1536]` weight image, and the CUDA skeleton copies it into the actual
    parameter allocation before launching `matmul_transb` over two complete
    token rows. The launch uses a 16x16 block and 384 x-direction grid blocks,
    performing 18,874,368 multiply-accumulates and producing 12,288 values.
    `relu_squared_f32` then applies upstream nanochat's
    `relu(x).square()` activation with 256 threads and 48 blocks. The checked
    summary records
    `[12, 96, 88080528, 88080528, 9437184, 37748736, 42, 7336, 43, 7344, 44, 7352, 2, 1536, 6144, 1, 49032549, 16, 384, 1, 20522830, 256, 48, 12288]`.
    The verifier checks all 12,288 matrix outputs and all 12,288 activation
    outputs; both currently match the reference exactly.
72. finish the layer-1 MLP projection and block residual:
    the stream manifest now binds `mlp.c_proj` topology row 13, parameter slot
    104, checkpoint/parameter offset 97,517,712, 9,437,184 weights / 37,748,736
    bytes, input `mlp_act` row 44 / slot 7352, `mlp_out` row 45 / slot 7360,
    residual input `res1` row 41 / slot 7328, and final block output `res2` row
    46 / slot 7368. A generated full-shape `[1536,6144]` projection image is
    copied into the actual parameter allocation. `matmul_transb` executes two
    complete token rows with a 16x16 block and 96 x-direction grid blocks,
    performing another 18,874,368 multiply-accumulates. The existing
    `residual_add` kernel then adds all 3,072 projection values to the original
    residual stream using 256 threads and 12 blocks. The checked summary records
    `[13, 104, 97517712, 97517712, 9437184, 37748736, 44, 7352, 45, 7360, 41, 7328, 46, 7368, 2, 6144, 1536, 1, 56754377, 16, 96, 1, 55604117, 256, 12, 3072]`.
    The verifier checks every `mlp_out` and `res2` value; both currently match
    the reference exactly.
73. cross the block boundary with nanochat's learned residual/x0 blend:
    a dedicated inter-layer manifest binds source layer 1, destination/scalar
    index 2, `resid_lambdas` topology row 158 / parameter slot 1264,
    `x0_lambdas` topology row 159 / parameter slot 1272, current `res2` row 46
    / slot 7368, initial `x0` saved-hidden row 4 / slot 7032, layer-2
    saved-hidden row 6 / slot 7048, and reusable `ln1` row 30 / slot 7240.
    Generated 24-element scalar buffers use upstream nanochat initialization;
    layer 2 reads FP32 values `1.14130437374115` and `0.186956524848938`.
    `interlayer_blend_f32` reads those values from the actual device parameter
    buffers and evaluates `resid_lambda * res2 + x0_lambda * x0` over all 3,072
    values with 256 threads and 12 blocks. `rmsnorm_f32` then normalizes both
    complete 1,536-wide rows into `ln1`. The checked inter-layer summary records
    `[1, 2, 158, 1264, 780142272, 780142272, 159, 1272, 780142296, 780142296, 2, 1066538563, 1044345224, 46, 7368, 4, 7032, 6, 7048, 30, 7240, 2, 1536, 3072, 12288, 256, 12, 256, 2, 1006632960, 1, 50430684, 1, 2108600949]`.
    Every blend and normalization output is checked; maximum absolute errors
    are `9.5367431640625e-07` and `4.76837158203125e-07`, respectively.
74. run the actual layer-2 Q/K/V projections:
    a dedicated attention-projection manifest binds layer 2 `ln1` row 30 /
    slot 7240 and the three `[1536,1536]` matrices: Q topology row 14 / slot
    112 / offset 106,954,896, K row 15 / slot 120 / offset 109,314,192, and V
    row 16 / slot 128 / offset 111,673,488. Each contains 2,359,296 weights /
    9,437,184 bytes. Generated full-shape deterministic parameter images are
    copied into the actual device parameter allocations. Three
    `matmul_transb` launches use 16x16 blocks and 96 x-direction grid blocks to
    project two complete token rows into Q row 32 / slot 7256, K row 33 / slot
    7264, and V row 34 / slot 7272. The checked summary records
    `[2, 2, 30, 7240, 2, 1536, 1536, 2359296, 9437184, 16, 96, 3072, 12, 128, 14, 112, 106954896, 106954896, 32, 7256, 15, 120, 109314192, 109314192, 33, 7264, 16, 128, 111673488, 111673488, 34, 7272, 1, 2132112313, 1, 23967829, 1, 37193445]`.
    The verifier checks all 9,216 Q/K/V values; all three outputs currently
    match exactly.
75. apply nanochat rotary embeddings and Q/K normalization:
    a dedicated rotary-Q/K manifest binds layer 2, two token positions, 12
    heads, 128 channels per head, a 64-channel split rotary dimension, Q row
    32 / slot 7256, and K row 33 / slot 7264. Generated FP32 cosine and sine
    assets use theta 100,000 for positions 0 and 1 and contain 128 values / 512
    bytes each. `rotary_qk_rmsnorm_f32` launches one 128-thread CTA per
    token/head, rotates each pair of half-head channels, computes
    parameter-free RMSNorm with epsilon `2^-7`, applies nanochat's `1.2` Q/K
    scale, and overwrites the actual Q/K workspace rows in place. The checked
    manifest is
    `[2, 2, 12, 128, 64, 2, 1203982336, 32, 7256, 33, 7264, 128, 512, 128, 24, 1006632960, 1067030938, 3072]`.
    The verifier checks all 6,144 post-rotary Q/K values. Both outputs have
    maximum absolute error `9.5367431640625e-07`; their XORs are `3003451887`
    and `3316830930`.
76. form layer-2 causal sliding-window attention scores:
    the local short-window formula is corrected to pinned nanochat's
    128-aligned quarter-context rule, changing D24 short layers from 768 to
    512 tokens. A generated score manifest binds rotary Q row 32 / slot 7256,
    rotary K row 33 / slot 7264, the real full score workspace row 35 / slot
    7280, 12 heads, 128 channels per head, scale `1/sqrt(128)`, causal masking,
    and a 512-token left window. The full benchmark workspace contains
    805,306,368 FP32 values / 3,221,225,472 bytes and is not falsely marked
    resident in this bounded run; the two-token probe allocates 48 values / 192
    bytes. `attention_scores_f32` consumes the actual `[T,H,D]` rotary Q/K
    rows directly and emits `[H,T,T]` scaled scores with rejected entries set
    to exact negative infinity. The checked manifest is
    `[2, 2, 512, 2, 12, 128, 32, 7256, 33, 7264, 35, 7280, 805306368, 3221225472, 48, 192, 1035273459, 4286578688, 32, 2, 1]`.
    All 48 scores are checked: 36 finite values, 12 exact causal masks,
    maximum finite absolute error `1.9073486328125e-06`, and XOR `2123684690`.
77. apply score softmax, aggregate V, and reassemble heads:
    a generated attention-value manifest binds the 48-value score probe, the
    full `probs` workspace row 37 / slot 7296, actual V row 34 / slot 7272,
    and real flattened `attn` output row 39 / slot 7312. The full probability
    workspace is 805,306,368 FP32 values / 3,221,225,472 bytes and remains
    represented by a 48-value / 192-byte bounded allocation. The existing
    row-wise `softmax` kernel runs 24 two-value rows with 32-thread CTAs,
    producing exact zero for every negative-infinity mask.
    `attention_value_f32` then multiplies `[H,T,T]` probabilities by the
    actual `[T,H,D]` V rows and writes directly in contiguous `[T,H,D]` order,
    equivalent to nanochat's head reassembly into `[T,H*D]`. All 3,072 output
    values are written into the real 50,331,648-value / 201,326,592-byte
    `attn` workspace. The checked manifest is
    `[2, 2, 12, 128, 48, 192, 37, 7296, 805306368, 3221225472, 48, 192, 34, 7272, 39, 7312, 50331648, 201326592, 3072, 12288, 24, 2, 32, 24, 256, 12, 0, 1065353216]`.
    Probability maximum absolute error is `5.960464477539063e-08`, every
    masked probability is exact zero, row-sum maximum error is
    `5.960464477539063e-08`, and attention-output maximum absolute error is
    `1.1920928955078125e-07`. Bounded residency is now 110 buffers /
    4,533,315,144 bytes.
78. apply layer-2 attention output projection and residual:
    a generated attention-output manifest binds layer-2 `attn.c_proj`
    topology row 17 / parameter slot 136 / checkpoint and parameter offset
    114,032,784, input `attn` row 39 / slot 7312, projection output row 40 /
    slot 7320, saved-hidden residual row 6 / slot 7048, and `res1` row 41 /
    slot 7328. A deterministic full `[1536,1536]` parameter image containing
    2,359,296 weights / 9,437,184 bytes is copied into the actual parameter
    allocation. `matmul_transb` projects both complete token rows using a
    16x16 block and 96 x-direction grid blocks, then `residual_add` combines
    all 3,072 values with the verified inter-layer residual using 256 threads
    and 12 blocks. The checked manifest is
    `[2, 2, 17, 136, 114032784, 114032784, 2359296, 9437184, 39, 7312, 40, 7320, 6, 7048, 41, 7328, 2, 1536, 1536, 16, 96, 256, 12, 3072]`.
    Both projection and `res1` match exactly; their XORs are `56107893` and
    `51144379`. Bounded residency is now 111 buffers / 4,542,752,328 bytes,
    including 91 persistent buffers / 113,282,248 bytes.
79. complete the layer-2 RMSNorm and MLP path:
    a generated block-MLP manifest binds `res1` row 41 / slot 7328, `ln2` row
    42 / slot 7336, layer-2 `c_fc` topology row 18 / parameter slot 144 /
    offset 116,392,080, `fc` row 43 / slot 7344, ReLU-squared row 44 / slot
    7352, layer-2 `c_proj` topology row 19 / parameter slot 152 / offset
    125,829,264, `mlp_out` row 45 / slot 7360, and final `res2` row 46 / slot
    7368. Both full parameter images contain 9,437,184 weights / 37,748,736
    bytes and are copied into their actual allocations. The runtime executes
    two-row parameter-free RMSNorm, a `[1536,6144]` expansion, ReLU-squared
    over 12,288 values, a `[6144,1536]` projection, and the final 3,072-value
    residual addition. The checked manifest is
    `[2, 2, 41, 7328, 42, 7336, 2, 1536, 3072, 12288, 1006632960, 256, 2, 18, 144, 116392080, 116392080, 9437184, 37748736, 43, 7344, 44, 7352, 6144, 12288, 49152, 16, 384, 256, 48, 19, 152, 125829264, 125829264, 9437184, 37748736, 45, 7360, 46, 7368, 16, 96, 256, 12]`.
    `ln2` maximum absolute error is `9.5367431640625e-07`; expansion,
    activation, projection, and `res2` match exactly. Their XORs are
    `37187599`, `64210502`, `40435335`, `55375754`, and `42689619`.
    Bounded residency is now 113 buffers / 4,618,249,800 bytes, including 93
    persistent buffers / 188,779,720 bytes.
80. generalize and execute the next block transition:
    `block_transition_probe` now emits the existing 30-field inter-layer ABI
    for any valid source layer, while `interlayer_probe` remains the compatible
    layer-1-to-2 wrapper. The generated layer-2-to-3 contract binds source
    `res2` row 46 / slot 7368, layer-0 `x0` row 4 / slot 7032, destination
    saved-hidden row 7 / slot 7056, reusable `ln1` row 30 / slot 7240, and
    scalar index 3. The runtime applies the actual `resid_lambdas[3]` and
    `x0_lambdas[3]` device parameters over all 3,072 values, then RMS-normalizes
    both complete rows. The checked manifest is
    `[2, 3, 158, 1264, 780142272, 780142272, 159, 1272, 780142296, 780142296, 3, 1066502091, 1043907557, 46, 7368, 4, 7032, 7, 7056, 30, 7240, 2, 1536, 3072, 12288, 256, 12, 256, 2, 1006632960]`.
    Blend and `ln1` maximum absolute errors are
    `9.5367431640625e-07` and `4.76837158203125e-07`; their XORs are
    `51718816` and `37283121`. Bounded residency is now 114 buffers /
    4,819,576,392 bytes: 93 persistent buffers / 188,779,720 bytes and 21
    workspace buffers / 4,630,796,672 bytes.
81. enter layer 3 through a reusable projection stage and apply the actual
    value residual:
    the attention projection launcher now accepts a manifest base, so the same
    assembly implementation executes both layer 2 and layer 3. A generated
    layer-3 projection manifest binds `ln1` row 30 / slot 7240 to layer-3 Q/K/V
    topology rows 20/21/22 and parameter slots 160/168/176, writing the shared
    Q/K/V rows 32/33/34 at slots 7256/7264/7272. All three 2,359,296-weight
    parameter images are copied into their actual allocations and all 9,216
    projected values are checked; each projection has maximum absolute error
    `2.384185791015625e-07`, with XORs `2144617365`, `10674501`, and
    `44690224`.
    A separate 29-field value-residual manifest follows the pinned upstream
    attention ordering: layer-3 gate topology row 24 / slot 192 consumes the
    first 12 channels of `ln1`, computes
    `3 * sigmoid(ve_gate(ln1[..., :12]))` per KV head, and scales a streamed
    two-token slice from value-embedding topology row 164 before adding it in
    place to V. The checked manifest is
    `[3, 3, 24, 192, 144703632, 144703632, 144, 576, 164, 1312, 830473994, 830473994, 50331648, 201326592, 30, 7240, 34, 7272, 29, 7232, 2, 12, 128, 12, 3072, 12288, 256, 12, 1077936128]`.
    The new `value_residual_f32` PTX kernel checks every updated V value with
    maximum absolute error `1.1920928955078125e-07` and XOR `2308613652`.
    This distinguishes the earlier value-embedding transport probes from the
    model-semantic operation, which modifies V inside attention rather than the
    residual stream. Bounded residency is now 117 buffers / 4,847,887,944
    bytes: 96 persistent buffers / 217,091,272 bytes and 21 workspace buffers /
    4,630,796,672 bytes.
82. carry layer-3 Q/K through rotary normalization and form attention scores:
    the rotary launcher now accepts a manifest base, so layer 2 and layer 3 use
    the same assembly implementation. The generated layer-3 rotary contract
    binds Q/K rows 32/33 at slots 7256/7264, two positions, 12 heads, 128
    channels per head, theta 100,000, epsilon `2^-7`, and 1.2 Q/K scaling.
    Both complete 3,072-value outputs have maximum absolute error
    `9.5367431640625e-07`; Q/K XORs are `2965857073` and `3488396554`.
    A generated layer-3 score manifest then selects the layer's full
    2,048-token attention window rather than layer 2's 512-token short window.
    The bounded two-token launch computes all 48 scaled QK values, producing 36
    finite scores and 12 exact negative-infinity causal masks. Maximum finite
    absolute error is `1.9073486328125e-06` and the score XOR is `2125451978`.
    Residency remains 117 buffers / 4,847,887,944 bytes because rotary caches
    and bounded score storage are temporary allocations.
83. normalize layer-3 scores and aggregate the gated V tensor:
    a generated layer-3 attention-value manifest binds the 48-value score probe,
    48-value probability probe, gated V row 34 / slot 7272, and flattened
    `attn` row 39 / slot 7312. The runtime keeps the bounded layer-3 score
    allocation alive through 24 row-wise softmax CTAs, then reuses the existing
    attention-value kernel to multiply those probabilities by the already
    value-residual-updated V tensor and directly reassemble all 3,072 output
    values. All 12 causal masks remain exact zero, maximum probability error is
    `2.9802322387695312e-08`, maximum row-sum error is
    `1.1920928955078125e-07`, and probability XOR is `11206158`.
    The complete attention output has maximum absolute error
    `1.1920928955078125e-07` and XOR `2331868294`.
84. apply layer-3 attention output projection and the saved-hidden residual:
    a generated attention-output manifest binds layer-3 `attn.c_proj` topology
    row 23 / parameter slot 184 / checkpoint offset 142,344,336, flattened
    `attn` row 39 / slot 7312, `attn_proj` row 40 / slot 7320, layer-3 saved
    hidden row 7 / slot 7056, and `res1` row 41 / slot 7328. The runtime uses a
    manifest-based output-stage macro to copy the full 2,359,296-weight image
    into its actual allocation, project both token rows, and add the original
    pre-norm layer-3 residual. The checked manifest is
    `[3, 3, 23, 184, 142344336, 142344336, 2359296, 9437184, 39, 7312, 40, 7320, 7, 7056, 41, 7328, 2, 1536, 1536, 16, 96, 256, 12, 3072]`.
    Projection and `res1` both match exactly, with XORs `2243535774` and
    `51355926`. Bounded residency is now 118 buffers / 4,857,325,128 bytes:
    97 persistent buffers / 226,528,456 bytes and 21 workspace buffers /
    4,630,796,672 bytes.
85. complete the layer-3 RMSNorm and MLP residual path:
    a generated block-MLP manifest binds layer-3 `res1` row 41 / slot 7328,
    `ln2` row 42 / slot 7336, `c_fc` topology row 25 / parameter slot 200 /
    offset 144,703,776, `fc` row 43 / slot 7344, ReLU-squared row 44 / slot
    7352, `c_proj` topology row 26 / parameter slot 208 / offset 154,140,960,
    `mlp_out` row 45 / slot 7360, and final `res2` row 46 / slot 7368. A
    manifest-based five-stage macro executes parameter-free RMSNorm, the
    `[1536,6144]` expansion, ReLU-squared over 12,288 values, the
    `[6144,1536]` projection, and the 3,072-value residual addition. The
    checked manifest is
    `[3, 3, 41, 7328, 42, 7336, 2, 1536, 3072, 12288, 1006632960, 256, 2, 25, 200, 144703776, 144703776, 9437184, 37748736, 43, 7344, 44, 7352, 6144, 12288, 49152, 16, 384, 256, 48, 26, 208, 154140960, 154140960, 9437184, 37748736, 45, 7360, 46, 7368, 16, 96, 256, 12]`.
    `ln2` maximum absolute error is `4.76837158203125e-07`; expansion,
    activation, projection, and `res2` match exactly. Their XORs are
    `38774733`, `65045262`, `1893186057`, `219949884`, and `2084944294`.
    Bounded residency is now 120 buffers / 4,932,822,600 bytes: 99 persistent
    buffers / 302,025,928 bytes and 21 workspace buffers / 4,630,796,672
    bytes. This is the first fully verified value-embedding-enabled block from
    learned inter-layer transition through final block residual.
86. execute the first generated layer-forward plan in one assembly loop:
    a generated plan now describes layers 2 and 3 with their saved-hidden and
    shared ln1 rows, Q/K/V/output and MLP parameter bindings, optional
    value-residual rows, attention-window branch, reusable res2 row, RMSNorm
    geometry, and enabled-stage mask. The assembly loop consumes both rows,
    validates all stage links, resolves one 512-token and one 2,048-token
    branch, resolves one value-disabled and one value-enabled branch, and
    launches the same RMSNorm stage twice from the plan-selected saved-hidden
    rows. The loop reports bounds 2 through 3, branch counts `[1,1,1,1]`, two
    launches, and exact output XORs `2108600949` and `37283121`. This is the
    first compute-bearing layer loop; transition, attention, value residual,
    and MLP execution still use the previously verified stage paths and must be
    moved under this loop before extending it to all 24 layers.
87. extend the generated layer loop through Q/K/V and optional value residual:
    the plan now has 50 fields, adding explicit reusable Q/K/V output rows and
    slots, projection launch geometry, and optional streamed value-residual
    geometry. The same two-row assembly loop now executes six parameter-slot
    selected Q/K/V matmuls after RMSNorm. Layer-2 Q/K/V XORs are `2132112313`,
    `23967829`, and `37193445`; layer-3 projection XORs are `2144617365`,
    `10674501`, and `44690224`. The loop then takes one value-disabled skip and
    one value-enabled launch of the actual input-dependent gated residual,
    producing post-branch V XORs `37193445` and `2308613652`. Every result is
    checked against the independent hand-written stage output. Rotary, QK
    scores, softmax/value aggregation, output projection, MLP, and inter-layer
    transition remain outside the generated loop.
88. move rotary Q/K normalization and scaling into the generated layer loop:
    the forward plan now has 59 fields, adding per-layer head geometry, rotary
    width and position count, trig-cache size, launch geometry, RMSNorm
    epsilon, and Q/K scale. One temporary cosine/sine cache is allocated around
    the two-row loop, and the same in-place rotary kernel is dispatched for Q
    and K from each row after projection and optional value residual. The four
    loop outputs exactly match the independent stage paths, with layer-2 Q/K
    XORs `3003451887` and `3316830930` and layer-3 Q/K XORs `2965857073` and
    `3488396554`. Scaled causal/windowed score formation is now the next
    attention stage outside the generated loop.
89. move scaled causal/windowed QK score formation into the generated loop:
    the forward plan now has 68 fields, adding the reusable score-workspace
    binding, bounded score count and byte size, score scale, negative-infinity
    mask representation, launch geometry, and causal flag. One bounded
    temporary score allocation is reused by both plan rows. The generated loop
    now dispatches score formation immediately after rotary Q/K, selecting the
    512-token layer-2 window and 2,048-token layer-3 window directly from each
    row. Both finite values and exact causal masks match the independent paths,
    with XORs `2123684690` and `2125451978`. Softmax and gated-V aggregation
    are now the next attention stages outside the loop.
90. complete softmax and V aggregation inside the generated layer loop:
    the forward plan now has 82 fields, adding bounded probability-workspace
    sizing, flattened attention-output row/slot and size, plus softmax and
    aggregation launch geometry. One temporary probability buffer is reused
    across both rows. The loop normalizes each bounded score tensor, preserving
    exact zero probability for causal masks, then aggregates against projected
    V for layer 2 and value-residual-updated V for layer 3 into the real shared
    `attn` workspace. Probability XORs are `11225007` and `11206158`; flattened
    attention-output XORs are `5170915` and `2331868294`. All four outputs
    exactly match the independent stage paths. Attention output projection and
    the saved-hidden residual are now the next stages outside the loop.
91. complete the attention output projection and residual inside the loop:
    the forward plan now has 91 fields, adding the real `attn_proj` and `res1`
    workspace bindings, output-weight byte count, matmul geometry, and residual
    geometry. For each row, the loop stages the deterministic layer-specific
    `attn.c_proj` image into its real parameter slot, projects the flattened
    attention workspace, and adds the row-selected saved-hidden residual.
    Projection XORs are `56107893` and `2243535774`; final `res1` XORs are
    `51144379` and `51355926`. All four outputs exactly match the independent
    layer paths. The generated loop now covers the complete attention
    sub-block from pre-attention RMSNorm through `res1`; `ln2`, MLP, and the
    next inter-layer transition remain outside it.
92. complete `ln2`, MLP, and final `res2` inside the generated loop:
    the forward plan now has 115 fields, adding `ln2`, expansion, activation,
    projection workspace bindings, MLP dimensions and byte counts, both real
    parameter-stage sizes, and all five launch geometries. Each row now runs
    parameter-free RMSNorm, the actual `c_fc` expansion, ReLU-squared, the
    actual `c_proj` contraction, and the final `res1` residual addition.
    Layer-2 XORs are `37187599`, `64210502`, `40435335`, `55375754`, and
    `42689619`; layer-3 XORs are `38774733`, `65045262`, `1893186057`,
    `219949884`, and `2084944294`. All ten intermediates exactly match the
    independent block paths. A generated row now executes one complete
    transformer block from saved-hidden RMSNorm through final `res2`;
    inter-layer transition remains the final two-row consolidation step.
93. integrate successor transition and terminal-row semantics:
    the forward plan now has 131 fields. Each row carries either an explicit
    successor contract or a terminal marker. Row 0 stages the learned residual
    and x0 scalar arrays, blends its loop-generated layer-2 `res2` with the
    original `x0` into layer 3's saved-hidden row, and RMS-normalizes that row
    into the shared layer-3 `ln1` input before row 1 executes. Row 1 terminates
    without a successor. The loop reports one successor and one terminal row;
    blend and normalized-input XORs are `51718816` and `37283121`, exactly
    matching the independent transition path. The two-row path is now a single
    generated control loop covering complete blocks and their boundary.
94. generate and assembly-validate the authoritative 24-layer forward plan:
    the generator now emits a 24 x 131 `layer_forward_plan_i64.bin` plus a
    separately named two-row compute-probe plan. Layer 0 uses an explicit
    initial-input contract binding saved-hidden row 0 to shared `ln1`; layers
    1 through 23 are sourced by their predecessor transitions. The assembly
    runtime walks all 3,144 fields before the CUDA probe and verifies layer
    order `0..23`, 18 short-window rows, 6 long-window rows, 12 value-enabled
    rows, 23 successors, one terminal, and whole-plan XOR `-1006639191`.
    The complete-block CUDA path still executes the two-row probe. Full
    24-layer compute now requires a moving residency frontier that stages one
    layer's six matrix parameters and optional value state while retaining only
    live saved-hidden rows and reusable workspaces.
95. define and validate the 24-layer moving-residency frontier:
    the generator now emits a 24 x 29 `forward_residency_plan_i64.bin` mapping
    every row's logical Q/K/V/output/MLP/gate slots onto seven fixed physical
    parameter-buffer IDs. It also maps saved-hidden state onto three physical
    buffers: permanent `x0` plus parity-swapped current/next buffers. For the
    bounded two-token path, the constant frontier capacity is `113,283,648`
    bytes: `113,246,784` parameter bytes and `36,864` hidden bytes. Assembly
    validates all logical-slot links, physical IDs, 12 gate-active rows, 23
    successor aliases, constant capacities, and whole-plan XOR `-1249`.
    Physical CUDA allocation and per-row pointer-table rebinding are not yet
    applied; the existing complete two-row CUDA probe remains unchanged.
96. allocate and exercise the physical moving frontier on CUDA:
    after the existing fixed-residency probe is freed, the runtime allocates the
    seven parameter and three hidden frontier buffers exactly once, totaling
    `113,283,648` bytes. It walks all 24 residency rows, rebinds each row's
    logical parameter and saved-hidden slots to those physical pointers, and
    launches a real `vec_copy` PTX probe through every row's rebound Q/K aliases.
    The checked evidence is 10 allocations, 24 rebinds, 24 launches, 24
    current-hidden checks, 23 successor-hidden checks, and 10 frees. The summed
    alias-probe checksum is `51237617664`. Full block kernels are not yet
    dispatched through these frontier aliases; they still consume the separate
    two-row compute-probe plan.
97. dispatch all-layer RMSNorm and Q/K/V through the moving frontier:
    the writable 24-row dispatch table now drives one RMSNorm plus three
    projection launches for every authoritative row. Each row binds `ln1` to a
    bounded norm buffer and aliases Q/K/V outputs onto three parameter-frontier
    buffers that are dead until later block stages, preserving the existing
    10-buffer, `113,283,648`-byte frontier. The runtime verifies 24 identical
    RMSNorm checksums and 72 matching Q/K/V projection checksums, while the
    Python checker compares the final Q/K/V buffers against independent matrix
    references. Rotary Q/K is the next complete-block stage to migrate.
98. dispatch rotary Q/K through the authoritative frontier:
    two shared 12,288-byte trig buffers are allocated once, seeded from the
    generated rotary tables, and reused for in-place Q/K rotation, per-head
    RMSNorm, and scaling on every row. The runtime checks 48 matching launches,
    and the Python verifier independently reconstructs both final tensors.
99. dispatch bounded attention scores through the authoritative frontier:
    one 192-byte score workspace is allocated once and reused for all 24 rows.
    Each row consumes its rotated Q/K aliases plus its generated attention
    window and score scale. The runtime checks 24 matching launches and the
    verifier reconstructs scaled causal scores exactly. Optional value residual
    must be migrated before value aggregation so the 12 value-enabled rows do
    not silently aggregate the ungated V projection.
100. dispatch optional value residual and attention aggregation:
    expired Q/K storage is rebound as the streamed value input and flattened
    attention output, while one shared 192-byte probability buffer is allocated
    once. All 12 value-enabled rows run the gate/residual kernel, all 12
    disabled rows preserve projected V, and every row runs softmax plus value
    aggregation. Exact branch samples and independent NumPy references validate
    probabilities and both attention-output branches.
101. dispatch attention output and the complete MLP:
    output projection/residual and all five MLP kernels now execute for every
    authoritative row. The liveness map retains `res1` in the expired Q
    parameter buffer, uses the shared norm buffer for `ln2`, and reuses expired
    K/V/output parameter buffers for FC, activation, projection, and `res2`
    workspaces. No large frontier allocation is added. Both value branches are
    checked at every stage.
102. dispatch successor transitions and terminal semantics:
    two shared 96-byte scalar buffers stage the residual/x0 lambdas. The first
    23 rows launch the generated blend and successor normalization through the
    parity-swapped hidden aliases; row 23 takes the terminal path. The final
    transition tensors match the independent reference. The complete bounded
    block implementation now executes 442 plan-driven kernels across the
    authoritative rows. The next step is semantic consolidation: seed only row
    0, consume each generated successor as the next row's input, and replace
    equal-per-branch probe checks with rolling/final chained-forward checks.
103. consolidate the authoritative rows into one chained forward pass:
    only row 0 is seeded and normalized. Each of rows 1 through 23 consumes the
    hidden state and `ln1` produced by its predecessor transition. Runtime
    summaries now retain launch counts plus latest/final samples instead of
    requiring equal checksums across independently seeded rows. The verifier
    independently reproduces all 24 layers, checks the last enabled and
    disabled value branches, final row outputs, and final predecessor
    transition. The chained pass retains the same bounded frontier capacity and
    all D24/PTX regression gates pass.
104. add positioned-read support for packed checkpoint streaming:
    `sys_pread` wraps Linux `pread64`, including the required fourth-argument
    register move. The runtime regression reads a slice by offset and then
    confirms a sequential read still begins at byte zero. This supplies the
    file-I/O primitive needed to stage noncontiguous checkpoint-indexed tensors
    into the moving parameter frontier.
105. exercise checkpoint-indexed parameter streaming through every frontier row:
    the generator emits a 156-row stream plan covering each layer's Q/K/V,
    attention-output, MLP-FC, and MLP-projection tensors plus the 12 optional
    value gates. Every row carries its topology row, logical slot, physical
    frontier ID, authoritative checkpoint byte offset, compact fixture offset,
    and transfer size. Assembly opens the source once, performs 156 positioned
    reads, stages 624 fingerprint values through the actual rebound parameter
    pointers, copies them back, and validates both stream contents and
    checkpoint-offset aggregation. The subsequent chained 24-layer computation
    remains green. Replacing compact fingerprints with full tensor reads from a
    real packed initialization checkpoint is now an ABI-compatible runtime
    change rather than a new control-flow design.
106. stream complete initialized tensors just in time and consume them in compute:
    the stream plan now transfers all 679,478,976 matrix/gate values referenced
    by the 24 rows, totaling 2,717,915,904 bytes, through one reusable
    37,748,736-byte host staging map. A deduplicated 109 MiB source image stores
    one full initialized Q, K, V, output, MLP-FC, MLP-projection, and gate
    tensor while each stream row retains its real packed-checkpoint byte
    offset. Q/K/V and gate tensors load before attention; output, FC, and
    projection tensors reload only when their aliased physical buffers become
    live as parameters. Frontier mode no longer performs explicit synthetic
    weight copies inside the compute macros: the chained kernels consume the
    streamed dense tensors directly. The full D24, runtime, schedule, and PTX
    gates pass.
107. define and assembly-validate the authoritative D24 backward plan:
    the generator emits 24 reverse rows with 49 fields each, ordered layer
    `23..0`. Every row binds Q/K/V/output/gate/MLP topology and parameter slots
    to generated scratch-gradient and accumulated-gradient slots, carries the
    retained/recomputed activation bindings and geometry, records value-branch
    and predecessor semantics, and alternates two physical activation-gradient
    buffers. A pure assembly validator checks reverse order, all 156 active
    parameter-gradient links, optional gate sentinels, branch counts, and the
    complete plan checksum.
108. execute the first terminal-layer D24 backward stage:
    the chained runtime resolves both `matmul_transb` backward kernels for the
    terminal MLP projection. It computes all 12,288 activation gradients from a
    deterministic upstream `dres2`, then computes all 9,437,184 projection
    weight gradients into the scratch-gradient slot named by backward row 0.
    Python independently verifies the complete activation gradient and a
    two-output-row weight-gradient sample. This is the first D24
    forward-to-backward path using streamed dense parameters and generated
    gradient storage.
109. close the complete terminal block derivative:
    backward now covers MLP, attention output, attention value/softmax/scores,
    inverse rotary plus per-head RMSNorm, Q/K/V projections, optional value
    residual, LN1 residual routing, and the predecessor transition. The block
    body is one callable routine driven by the active reverse-plan row.
110. execute the authoritative reverse plan across all 24 layers:
    one reverse loop runs every block derivative and all 23 transitions.
    Bounded prefix replay reconstructs overwritten odd-row forward state while
    preserving the existing ten-buffer frontier. The independent NumPy model
    checks all transition scalar pairs, accumulated x0, and representative
    parameter gradients across every row and both value-residual branches.
111. persist every complete layer gradient by checkpoint offset:
    all 156 Q/K/V/output/gate/MLP gradient tensors are copied through one
    bounded host staging buffer and written with `pwrite64` into a 2.72 GB
    gradient image. Runtime tests verify positioned-write file-offset semantics,
    and the D24 checker reads samples back through every generated stream-plan
    checkpoint offset.
112. generate the pinned mixed AdamW/Muon optimizer contract:
    a 10-row integer group index distinguishes six AdamW groups from four
    shape-specific Muon groups. A complete `5568 x 10 x 7` float schedule
    records per-step LR, Adam betas/epsilon/decay and bias corrections, plus
    Muon momentum, beta2, shape-scaled LR, and cosine cautious weight decay.
    Python recomputes the full schedule and assembly validates dispatch metadata
    plus first/final schedule rows. A separate exact optimizer-state index keeps
    full parameter and first-moment rows while reducing every Muon second moment
    to its upstream row/column-factored count; both checkers validate all 525
    contiguous state rows.
113. implement and integrate the first authoritative Muon optimizer group:
    generic PTX kernels now cover momentum/Nesterov blending, Frobenius
    normalization, tall/wide Gram formation, all five Polar Express polynomial
    iterations, row/column-factored variance normalization, and cautious decay.
    Deterministic tall, wide, and square fixtures verify updated parameters,
    full momentum, factored second moments, and normalized updates against
    NumPy. A generated 12-row D24 plan then binds every value-gate matrix to its
    parameter source, persisted gradient, schedule group, and exact optimizer
    state offsets. All 12 real updates pass and are positioned into an 11.28 GB
    sparse optimizer checkpoint. The square case explicitly uses nanochat's
    wide Polar branch but row-factored variance branch.
114. scale Polar Express kernels to benchmark matrix geometry:
    shared-memory 16x16 tiled matmul and Gram kernels replace serial output-dot
    products and pass non-multiple 31x19 tall/wide references. The generator now
    emits a complete 156-row D24 Muon matrix plan: 12 gates, 96 square
    1536x1536 matrices, 24 wide 1536x6144 FC matrices, and 24 tall 6144x1536
    projections. The production assembly path executes one real 1536x1536 Q
    update from its persisted D24 gradient and writes all three exact states.
    A full CUDA/PyTorch reference verifies every value with max parameter error
    `2.98e-8`, exact momentum, max factored-state error `1.96e-11`, and max
    normalized-update error `2.67e-6`.

`tools/check_tiny_transformer_training_loop_gpu.py` compares those final GPU
weights, optimizer states, per-step pre-update losses, and per-batch plus mean
validation loss/BPB to the CPU reference, and confirms that assembly consumed
the runtime and optimizer schedule manifests. It also checks manifest byte
counts against the actual loss, validation-loss, checkpoint, and optimizer
schedule output files.
`tools/check_tiny_transformer_checkpoint.py` verifies the packed GPU checkpoint
against the checkpoint metadata/index and the CPU final-state reference.
`tools/check_tiny_transformer_checkpoint_eval.py` unpacks the GPU checkpoint as
model weights, reruns the deterministic validation set, and verifies the
resulting per-batch and mean loss/BPB against the reference.
`tests/test_tiny_transformer_checkpoint_eval.asm` is an eval-only assembly/PTX
harness: it loads the packed checkpoint parameter slice using checkpoint-index
offsets/counts, consumes the runtime schedule for validation loop bounds, split
offsets, token/target and loss-output sizing, forward-pass launch geometry, and
activation workspace allocation, runs the validation forward loop without
training or optimizer state, and writes losses checked by
`tools/check_tiny_transformer_checkpoint_eval_gpu.py`.
`tools/write_nanochat_loop_summary.py` emits a nanochat-style local summary with
`step`, `total_training_time`, `val_batches`, mean `val_loss`, and mean
`val_bpb`.
`tools/check_nanochat_loop_summary.py` verifies the generated summary against
the GPU binary outputs. CORE remains unavailable until real benchmark
evaluation exists; the current validation BPB is a deterministic tiny-token
surrogate, not the final benchmark BPB.

## Benchmark Schedule Contract

`tools/gen_benchmark_schedule.py` exports flat schedule manifests for a small
benchmark-schedule smoke case and for the nanochat-style depth-24 speedrun target.
The D24 manifest captures the fields that the assembly training loop must be
able to consume before it can scale beyond the tiny fixture:

1. model shape fields derived from depth, aspect ratio, head dimension, sequence
   length, and padded vocabulary
2. scaling parameter count and target training-token budget
3. auto power-of-two total batch size from the benchmark scaling rule
4. iteration count, total consumed tokens, device batch size, world size, and
   gradient accumulation steps
5. validation-token count, validation-step count, warmup steps, warmdown
   iteration count, LR batch scale, scaled weight decay, FLOP estimate, and the
   CORE threshold target
6. topology metadata and tensor rows for the D24 checkpoint/runtime parameter
   layout, including tensor IDs, kind IDs, layer indices, optimizer groups,
   offsets, counts, dimensions, checkpoint-state expansion, and optimizer-group
   count
7. a state-expanded `int64` checkpoint index for D24 parameter, AdamW
   first-moment, and AdamW second-moment storage, with checkpoint offsets derived
   from topology offsets plus each state base
8. a D24 device-slot index mapping every tensor row to parameter,
   accumulated-gradient, scratch-gradient, AdamW first-moment, and AdamW
   second-moment slots in the runtime pointer table
9. a D24 persistent allocation plan that combines tensor metadata, device
   slots, parameter counts, byte counts, and checkpoint offsets for every
   parameter/gradient/optimizer-state buffer the runtime must allocate
10. a D24 layer-parameter index mapping each transformer layer to its topology
    rows, parameter slots, attention window, optional value-embedding rows, and
    per-layer scalar offsets
11. a D24 activation/workspace plan covering token/target/loss buffers, saved
    hidden states, and reusable forward/backward scratch buffers with generated
    element counts, byte counts, dtype IDs, dimensions, and pointer slots
12. a D24 runtime policy manifest covering tiered guarded allocation row caps,
    total residency caps, cap-fit behavior, allocation tier IDs, and manifest
    row counts
13. a D24 parameter probe manifest covering a checkpoint-indexed parameter
    slice, real runtime parameter/scratch slots, shape, and probe length
14. a D24 parameter stage-plan manifest covering all bounded real-allocated
    parameter slices selected for checkpoint/data staging probes
15. a D24 layer probe manifest binding a layer-parameter row to a staged
    parameter slot, saved-hidden activation workspace row/slot, scratch slot,
    checkpoint offset, and probe length
16. a rotary-Q/K manifest binding attention outputs to head geometry, rotary
    cache dimensions, theta, RMSNorm epsilon, Q/K scale, and launch geometry
17. an attention-score manifest binding rotary Q/K rows, the generated
    per-layer causal/sliding-window contract, full workspace sizing, bounded
    probe sizing, score scale, mask representation, and launch geometry
18. an attention-value manifest binding score/probability probe geometry,
    full probability-workspace sizing, actual V and flattened attention rows,
    softmax geometry, V-aggregation geometry, and probability invariants
19. an attention-output manifest binding the actual layer projection
    parameter/checkpoint allocation, flattened attention input, saved residual,
    projection/res1 outputs, and matmul/residual launch geometry
20. a block-MLP manifest binding the completed attention residual to ln2,
    layer-specific `c_fc`/`c_proj` parameter and checkpoint allocations, shared
    MLP workspaces, final res2, and all five launch geometries
21. a parameterized block-transition manifest using the same stable inter-layer
    ABI to bind any completed block output to the next saved-hidden row,
    learned residual/x0 scalar index, reusable ln1 row, and launch geometry
22. a value-residual manifest binding a value-enabled layer's gate parameter,
    non-resident value-embedding table, normalized attention input, projected V
    row, bounded streamed rows, and exact gated-update launch geometry
23. a dense layer-forward plan binding each layer to its saved-hidden and ln1
    rows, Q/K/V/output and MLP topology rows and parameter slots, reusable Q/K/V
    output rows, projection geometry, optional streamed value-residual rows and
    geometry, rotary head/cache/launch geometry, attention-window branch,
    bounded score/probability geometry, flattened attention-output binding,
    softmax/aggregation launch geometry, output-projection/res1 workspace and
    launch geometry, complete ln2/MLP workspace and launch geometry, reusable
    res2 row, optional successor transition bindings and launch geometry,
    RMSNorm geometry, and enabled-stage mask

`tools/check_benchmark_schedule.py` verifies the binary manifests against the
Python schedule reference and checks the integer invariants that the runtime
depends on. `tests/test_benchmark_schedule_manifest.asm` reads the generated
D24 `int64` manifest directly, recomputes `grad_accum_steps`,
`total_tokens`, and `eval_steps`; it also reads the D24 topology manifest,
checks contiguous parameter offsets, checkpoint row/value totals, tensor IDs,
and core parameter counts, then reads the generated D24 checkpoint index and
checks state-major order, copied row metadata, contiguous checkpoint offsets,
and final allocation size. It also reads the D24 device-slot index and checks
the parameter, accumulated-gradient, scratch-gradient, and AdamW state pointer
slots, then reads the D24 persistent allocation plan and validates slot,
count/byte-count, tensor-metadata, and checkpoint-offset relationships. It
also reads the D24 layer-parameter index and validates per-layer topology row,
parameter-slot, value-embedding, attention-window, and scalar-offset
relationships. It also reads the D24 activation/workspace plan and validates
workspace-slot, count/byte-count, saved-hidden, token/target, loss, and core
scratch-buffer relationships. It also reads the D24 runtime policy manifest
and validates the generated cap contract. It also reads the D24 parameter probe
manifest and validates it against topology, checkpoint, and allocation rows. It
also reads the D24 parameter stage plan and validates each staged row against
topology, checkpoint, and allocation rows. It also validates the D24 layer
probe against the generated layer-param, activation/workspace, and stage-plan
rows, including head count, gate channels, head dimension, tile size, and
launch geometry. It also validates the D24 value-embedding stream manifest
against the generated value-embedding topology row, checkpoint offset,
non-resident source size, stream workspace row, tile slot, and launch geometry.
It writes compact checked manifests for the Python verifier.
`build/build_test_benchmark_schedule.sh` runs the complete CPU-only gate.
`build/build_test_d24_runtime_plan_skeleton.sh` runs the D24 runtime-plan
skeleton gate and verifies the pseudo-allocation/layer-walk summary plus the
bounded real CUDA allocation/free summary for the selected memory-budget tier,
generated runtime policy consumption, CUDA memory-budget reporting, and a real
HtoD/PTX-launch/DtoH probe over D24 workspace slots plus a checkpoint-indexed
parameter/scratch-slot probe, bounded multi-parameter staging, and a
layer-indexed, shape-checked, 12x12 activation-plus-staged-gate tile compute
probe plus streamed value-embedding table-slice, activation-row accumulation,
actual attention-projection/residual integration, and full-row parameter-free
RMSNorm plus actual `c_fc`, ReLU-squared, `c_proj`, and final block-residual
compute probes, followed by an actual parameter-buffer-driven inter-layer
blend, layer-2 attention-input RMSNorm, actual layer-2 Q/K/V projections, and
in-place rotary embedding plus per-head Q/K RMSNorm and scaling, followed by
scaled causal/sliding-window QK score formation, score softmax, actual V
aggregation, direct contiguous head reassembly into the real `attn` row, and
the actual layer-2 attention output projection plus residual connection,
followed by the complete layer-2 RMSNorm, MLP, and final residual path.
The same gate now also consumes the generic block-transition manifest to carry
the verified layer-2 `res2` output through the learned residual/x0 blend and
RMSNorm into layer 3's actual saved-hidden and `ln1` rows.
It then reuses the manifest-addressed projection launcher for layer-3 Q/K/V and
applies nanochat's actual input-dependent value-residual formula in the real V
workspace using the layer-3 gate parameter and a streamed value-embedding
slice.
The same path now continues through the manifest-addressed rotary launcher and
layer-3 long-window causal QK score formation.
Layer-3 softmax and value aggregation now consume those scores and the gated V
tensor, producing the complete real `attn` workspace row.
The layer-specific output projection and saved-hidden residual now complete
layer 3's attention sub-block in the real `attn_proj` and `res1` rows.
The manifest-based block-MLP stage now completes layer 3 through its final
`res2` output. The gate also consumes the generated two-row layer-forward plan
in one assembly control loop. It validates every layer-2/layer-3 stage binding,
resolves the 512/2,048 attention-window and disabled/enabled value-residual
branches, dynamically launches the shared saved-hidden-to-ln1 RMSNorm for both
rows, executes all six Q/K/V projections, and applies or skips the actual
value-residual kernel according to each plan row. It also reuses one temporary
trig cache to apply in-place rotary embedding, per-head RMSNorm, and Q/K scaling
to both layers, then reuses a bounded score buffer for each row's scaled
causal/windowed QK scores and a bounded probability buffer for softmax before
aggregating projected or gated V into the real flattened attention workspace.
It then applies the real layer output-projection parameter and saved-hidden
residual to produce `res1`, followed by `ln2`, real `c_fc`/`c_proj`,
ReLU-squared, and the final residual into `res2`. Non-terminal rows then apply
the learned residual/x0 blend and next-layer RMSNorm directly inside the loop.

Next training milestones:
- Accumulate gradients across the generated four microsteps and eight ranks
  before optimizer dispatch; the current D24 gradient image represents one
  deterministic bounded backward pass, not a benchmark training step.
- Replace the tiny validation BPB surrogate with real benchmark validation/BPB
  and CORE-eval plumbing once the model and dataset path scale beyond the
  deterministic tiny loop.

Milestone 115 completes step-0 Muon dispatch over the generated D24 matrix
plan. One bounded reusable device/host workspace now executes all 156 rows: 12
value gates, 96 square attention matrices, 24 wide FC matrices, and 24 tall MLP
projections. Each row consumes its generated shape-group schedule, starts from
zero step-0 momentum and factored variance, and writes updated parameters plus
exact optimizer state to positioned offsets in the 11.28 GB sparse checkpoint.
The independent checker validates persisted samples and complete factored state
for every row. Full 1536x1536, 1536x6144, and 6144x1536 CUDA/PyTorch references
all match with at most `2.98e-8` parameter error and exact momentum.

Milestone 116 introduces the benchmark gradient-reduction boundary. A generated
156-row plan binds every persisted matrix gradient to its exact byte offset and
declares the D24 schedule's four local microsteps, eight ranks, 32 total
contributions, and divisor. The generator also emits a 32-row contribution
manifest carrying contribution ordinal, microstep, rank, source kind, source
ordinal, source byte offset, scale bits, and divisor. A bounded assembly/PTX
harness streams one maximum matrix row per contribution through the manifest's
source offset, validates every contribution row, forms 32 deterministic
contribution fixtures from a separate sparse contribution-source image with 32
logical source segments. The rank-0 source segment for each of the four local
microsteps is a complete 156-row bounded backward image; every segment also
materializes complete gate, square, wide, and tall representative rows plus
bounded windows for the remaining rows. The harness accumulates their mean with
`accum_add_div_f32` and writes a positioned 2.72 GB reduced gradient image. The
base backward-gradient artifact stays unchanged.
Independent checks cover every row and complete gate, square, wide, and tall
representatives. The Muon dispatcher now names this reduced image as its input.
This proves the reduction and optimizer boundary plus the 4x8 contribution ABI;
the current manifest gives all 32 scheduled contributions distinct source
ordinals and segment offsets while source kind 0 still marks them as fixtures
derived from one bounded backward base image. Generating those 32
contributions from distinct real data-driven forward/backward passes and
performing cross-process rank exchange remain required for benchmark fidelity.

Milestone 117 adds the complete non-Muon optimizer dispatch contract. The
generated 19-row AdamW plan covers the language-model head, token embeddings,
12 value-embedding tables, residual lambdas, x0 lambdas, and both smear
scalars: 704,643,146 values across all six pinned AdamW groups. Every row binds
its topology identity, dimensions, schedule group, parameter/gradient byte
offsets, and exact full-sized first/second-moment offsets. Independent schedule
generation verifies complete coverage and exact equality. Executing these rows
still depends on producing their real gradients and materializing the full
non-matrix parameter checkpoint.

Milestone 118 adds bounded AdamW execution coverage for the non-Muon dispatch
contract. `tests/test_d24_adamw_optimizer.asm` walks all 19 generated AdamW
rows through a generated 19-row AdamW gradient-reduction plan. For each row it
forms up to 9,437,184 deterministic row samples with the same
`scalar_mul` + `accum_add_div_f32` PTX reducer used by the matrix path, writes
the reduced samples at each row's generated gradient checkpoint offset, reads
those samples back with `pread64`, reads matching parameter samples from a
sparse parameter-source image at each generated parameter offset, selects the
row's step-0 optimizer group schedule, runs the real `adamw_update` PTX kernel,
and writes updated parameter/first-moment/second-moment samples to a sparse
optimizer checkpoint at the generated state offsets.
`tools/check_d24_adamw_optimizer.py` validates every summary row against the
full AdamW plan, checks the sparse 5.54 GB parameter and gradient images plus
the 13.89 GB optimizer checkpoint size, rereads every positioned sample, and
compares CUDA outputs against an independent float32 reference. The residual
and x0 lambda rows now zero generated lambda index 0, which is unused by the
transition plan, and overwrite generated lambda indices 1 through 23 with the
real D24 backward transition-scalar gradients before running the same
32-contribution reducer. The schedule generator also emits an AdamW
gradient-coverage manifest that records the 46 real scalar slots, the two
unused zero lambda slots, 3,072 bounded WTE sample slots sourced from the real
accumulated x0/embedding-path gradient, 50,331,648 full `lm_head` slots sourced
from the checked lm-head loss boundary, and 36,864 bounded value-embedding
sample slots sourced from real per-layer streamed-value gradients across all 12
value-embedding rows, with the remaining unsampled WTE/value-embedding slots
and smear slots zero-backed. The transformer reverse pass
now starts from the bounded lm-head cross-entropy-derived `dres2` instead of
the older synthetic all-ones terminal seed. The bounded assembly harness now
consumes that manifest to select zero-fill, transition-scalar, x0-gradient,
lm-head-gradient, or streamed-value-gradient sources per AdamW row, and the
mixed gate asserts `fixture_value_count=0` for AdamW. This proves
executable AdamW row dispatch, generated
reduction-plan and coverage-manifest consumption, parameter-offset reads,
gradient-offset reads, partial real non-matrix gradient consumption,
state-offset persistence, schedule binding, and explicit zero/real accounting; it
does not yet replace the bounded samples with the complete 704,643,146-value
non-Muon update or full real gradients for the embedding/head/value-embedding/
smear AdamW rows.

Milestone 119 adds a mixed optimizer-dispatch boundary over the current D24
artifacts. `build/build_test_d24_optimizer_dispatch.sh` now generates the shared
D24 runtime gradients and reduced matrix-gradient image once, runs the existing
D24 Muon and AdamW CUDA gates in reuse mode, then
`tools/check_d24_optimizer_dispatch.py` verifies that their plans are disjoint
and jointly cover all 175 topology rows: 156 Muon matrix rows and 19 AdamW rows.
The checker also validates all ten optimizer
groups, both generated reduction plans, the 5,568-step schedule shape, and the
positioned sparse reduced-gradient, parameter-source, and optimizer-checkpoint
artifact sizes. It now also performs CPU-only Muon artifact sanity checks:
every Muon matrix row must have updated parameter samples, momentum samples
matching the current reduced gradients and step-0 momentum scalar, and finite
nonnegative factored second moments; the 12 gate rows must also match the
independent Muon reference and their persisted checkpoint slices. This prevents
stale or interrupted Muon outputs from passing the mixed dispatch checker on
layout alone. The dispatch script now exposes `D24_CPU_PREFLIGHT=1` to run the
non-CUDA schedule, runtime-artifact, reduction, AdamW, and mixed-dispatch
checkers and print the required CUDA rerun command when artifacts are stale.
The runtime, reduction, Muon, and AdamW build gates delete their generated
output artifacts immediately before launching CUDA, preventing interrupted runs
from reusing old outputs. It consumes the AdamW gradient-coverage manifest so the mixed gate
reports real scalar, WTE-sample, lm-head-sample, and all-value-embedding-row
sample coverage without conflating zero-backed slots with real non-matrix gradients.
The reducer fixture materialization rule is also generated now:
`*_gradient_contribution_materialization_i64.bin` records each reduction-row and
source-ordinal slice, including whether it is a rank-0 full source, a
representative matrix-shape row, or bounded-prefix materialization. The source
preparer and reducer checker consume that manifest, and the preparer accepts
the previous metadata stamp so existing 88 GB caches are reused when the
materialized contents are unchanged. The readable materialization report
currently shows only `source_kind=0` (`fixture_base_backward`). The assembly
reducer now accepts both the fixture kind and the storage-compatible
`source_kind=1` (`real_microstep_backward`) branch, while the source preparer
still receives only fixture-base rows from the current schedule. The preparer
can now populate future kind-1 rows from `D24_REAL_GRADIENT_SOURCE_DIR`, using
either `d24_frontier_backward_parameter_grads_source_N_f32.bin` or
`d24_frontier_backward_parameter_grads_microstep_M_rank_R_f32.bin` files with
the same checkpoint-offset layout as the bounded backward gradient image. A
local pilot gate,
`D24_ARTIFACT_CACHE=/tmp/minimalgpt_artifacts
D24_OUTPUT_CACHE=/tmp/minimalgpt_artifacts bash
build/build_test_d24_gradient_reduction_pilot.sh`, rewrites source ordinal 1 as
kind 1, builds a sparse real-source image from the bounded gradient image, runs
the CUDA reducer through the mixed source-kind manifest, and verifies the mixed
output. Real
per-microstep or per-rank backward sources therefore require generating kind-1
rows and producing those source files next, not changing the reducer's
file-offset storage path.
The generator also emits `*_adamw_kind_coverage_report.txt`, a readable
by-kind summary of row counts, values, real coverage, zero-backed coverage, and
fixture coverage; the schedule checker recomputes and validates that report so
the binary coverage manifest and human-readable status cannot drift.
This is an integration gate for optimizer dispatch coverage; it does not claim
that every AdamW value has a real non-matrix gradient or that the full
704,643,146-value AdamW update is materialized yet.

The D24 gate now also resolves nanochat-specific ReLU-squared and parameter-free
RMSNorm backward kernels. Its terminal reverse row recomputes the overwritten
FC pre-activation from retained `ln2` and streamed FC weights, differentiates
ReLU-squared in place, computes the complete FC activation gradient, writes the
full FC parameter gradient into the generated scratch slot, routes the result
through RMSNorm, and adds the MLP residual gradient. Independent NumPy checks
cover each complete activation tensor and representative rows from both large
parameter gradients.
It now continues through the attention output projection, reloading only the
overwritten V/gate/output parameters and recomputing terminal `ln1`, gated V,
and attention from retained probabilities. The output activation and parameter
gradients are followed by layout-native attention-value, softmax,
sliding-window score-mask, and Q/K score backward kernels. The verified reverse
frontier now reaches complete gradients of terminal rotary-normalized Q and K;
every activation gradient and representative output-weight rows are checked
against the independent 24-layer NumPy reproduction.
The fused rotary/per-head RMSNorm/scale derivative is now implemented as a
native PTX kernel. The terminal reverse row recomputes pre-rotary Q/K from
retained `ln1`, applies the exact normalization derivative and inverse rotation,
and produces complete Q/K projection-output gradients checked against NumPy.
One reusable parameter-gradient buffer now computes Q/K/V weight gradients in
the generated scratch slots while three complete input gradients accumulate
into `dLN1`. The enabled terminal value-residual branch also differentiates its
sigmoid gate, gate parameter, LN1 contribution, and streamed value row. These
outputs and their combined attention `dLN1` pass the independent NumPy checker.
The terminal block now closes through LN1 RMSNorm and its direct residual,
producing the complete gradient entering the preceding transition. Native PTX
transition kernels route that gradient to layer 22 `res2` and shared `x0`, and
reduce exact residual/x0 scalar gradients. The scalar kernel reconstructs the
overwritten layer-22 `res2` from retained successor state, preserving the
bounded frontier; all transition outputs pass NumPy checks.
Backward dispatch now derives forward-plan, residency-plan, reverse ordinal,
and reverse-plan offsets from one current layer index. Parameter reload scans
the authoritative stream plan by layer/stage/physical frontier ID, and every
scratch binding consumes the active reverse-plan row with invariant checks.
The complete terminal block body has been extracted into a stack-aligned
callable routine. Row 22 now restores the authoritative logical-to-physical
frontier bindings, reloads its six active parameter stages, and recomputes LN1,
Q/K/V, rotary attention, probabilities, res1/LN2, and the MLP activation before
calling that same routine. Ordinary attention backward uses the always-present
rotary head dimensions while the disabled value-residual fields remain zero.
The resulting complete row-22 hidden gradient passes an independent NumPy
derivative check, while row-23 diagnostics remain unchanged.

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

`tests/test_batched_attention_backward.asm` verifies the corresponding batched
attention backward kernels over `B=2, T=3, H=2, D=4`, including the SV backward,
softmax backward plus batched causal-mask/scale backward, QK backward,
batched output-transpose backward, and batched QKV gradient packing path.
