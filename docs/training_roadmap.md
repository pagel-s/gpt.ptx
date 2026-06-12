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
scratch-buffer relationships. It writes compact checked manifests for the
Python verifier.
`build/build_test_benchmark_schedule.sh` runs the complete CPU-only gate.

Next training milestones:
- Extend the real assembly training/checkpoint loop from the tiny single-block
  allocation-plan consumer to a D24 loop skeleton that allocates from the D24
  persistent allocation and activation/workspace plans, then walks the
  layer-parameter rows for multi-layer forward/backward.
- Replace the tiny validation BPB surrogate with real benchmark validation/BPB
  and CORE-eval plumbing once the model and dataset path scale beyond the
  deterministic tiny loop.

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
