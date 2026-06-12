# minimalgpt

A minimal, understandable, end-to-end nanoGPT-like inference runtime built with pure x86-64 assembly and PTX.

## Platform Assumptions
- Linux x86-64
- SysV ABI
- NASM syntax for assembly
- ELF64 binaries
- NVIDIA GPU with PTX JIT through libcuda (`libcuda.so.1`)
- FP32 first

## Philosophy
- Correctness over cleverness
- Simplicity over peak speed
- Inspectability over abstraction
- Incremental vertical slices
- Every new subsystem must come with a runnable test

## Rules ("Pure PTX + x86-64 assembly")
**Allowed in the core runtime:**
- x86-64 assembly (NASM)
- PTX kernels
- CUDA Driver API (called dynamically via `libcuda` from assembly)
- Build/linker/shell scripts

**Forbidden in the core runtime:**
- CUDA C++, C, C++, Rust, Triton
- High-level math libraries (cuBLAS, cuDNN, NCCL, etc.)
- Complex parsers (prefer flat binaries)
- Magic macros (unless they materially reduce duplication)

**Tools:**
Python/PyTorch are allowed ONLY in the `/tools` directory for offline weight exporting and golden test vector generation. They are strictly excluded from the runtime.

## Current Status
- Tiny FP32 inference is implemented and checked against exported reference tensors.
- Training work now has verified loss-gradient, SGD, AdamW, embedding backward,
  matmul backward, layernorm backward, GELU backward, attention backward, and
  tiny MLP, causal-attention, transformer-block, and tied-embedding tiny
  transformer training-step slices.
- Host-side training data work now has flat `int32` token-shard and train/val
  split reader tests plus PTX device-side batch materialization for next-token
  inputs and targets, including split-offset batches from a combined dataset.
- `tools/gen_tiny_transformer_training_loop.py` now defines the multi-step
  tiny-transformer training-loop reference contract over one deterministic
  split dataset, including persistent AdamW state, deterministic validation
  batches, a flat runtime schedule manifest for loop-control fields, output
  byte sizes, batch geometry, checkpoint metadata, activation/workspace element
  counts, and a warmup/warmdown-configured per-step optimizer schedule for
  AdamW launch scalars.
- `tests/test_tiny_transformer_training_loop.asm` now runs a 3-step
  assembly/PTX tiny-transformer training loop from that split dataset and
  checks final weights and AdamW moments, pre-update loss logs, mean
  post-training validation loss/BPB, a packed final checkpoint, and
  both Python and standalone assembly/PTX evaluation from that checkpoint. The
  loop now validates and consumes the generated runtime schedule for train/eval
  iteration counts, split offsets, timed training forward/backward launch
  geometry, and validation forward-pass tensor launch geometry, and consumes the
  generated optimizer schedule for LR, beta, epsilon, weight decay, and
  bias-correction scalars. The standalone checkpoint-eval harness also consumes
  the runtime schedule for validation loop bounds, split offsets, loss-output
  sizing, forward-pass launch geometry, and activation workspace allocation, and
  uses the checkpoint index for packed parameter offsets/counts.
  Loss-output allocation/writes and optimizer-schedule writes use manifest byte
  counts; packed checkpoint chunk writes, AdamW update counts, final parameter
  and optimizer-state dumps, and gradient-reset sizes use the generated
  checkpoint index counts; activation and non-parameter gradient workspaces use
  generated schedule element counts; flat 1D batch/elementwise/update kernels
  use ceil-grid launch sizing from schedule or checkpoint-index counts instead
  of one fixed tiny block; embedding forward/backward now tile the hidden
  dimension with schedule-derived `seq_len x ceil(model_dim / block)` launch
  geometry; matmul, tied-output matmul, and matmul backward kernels now run
  schedule-derived 16x16 output tiles in the loop and checkpoint-eval paths;
  attention split/mask/batched-matmul/transpose kernels now tile their
  `head_dim` or `seq_len` thread dimension through schedule-derived `grid.z`;
  rowwise bias-gradient now uses one CTA per output column with a shared-memory
  row reduction in the training loop; softmax forward now uses one CTA per row
  with shared-memory max/sum reductions in the training and checkpoint-eval
  paths; softmax backward now uses one CTA per row with a shared-memory dot
  reduction in the training loop; layernorm forward now uses one CTA per row
  with shared-memory mean/variance reductions in training and checkpoint-eval
  paths; layernorm backward input-gradient now uses one CTA per row with
  shared-memory row reductions in the training loop; layernorm weight-gradient
  now uses one CTA per column with a shared-memory row reduction in the training
  loop; cross-entropy gradient now uses one CTA per row with shared-memory
  max/sum reductions in the training loop; cross-entropy loss recording now
  uses one CTA per batch with a shared-memory row-loss reduction while
  preserving the scalar loss-output ABI; the training and checkpoint-eval
  harnesses now copy dataset bytes from runtime-schedule stream lengths and
  validate shape/count relationships against split and checkpoint metadata
  instead of hard-coding the tiny tensor dimensions, while still explicitly
  requiring the current 14-tensor/3-state checkpoint topology and single-world
  case; the tiny training loop now runs manifest-declared
  `device_batch_size = 2`, `grad_accum_steps = 2` training microbatches over
  `batch * seq_len` rows, uses batch-aware token materialization and embedding
  kernels so positional gradients wrap by sequence slot, averages scratch
  parameter gradients with `accum_add_div_f32`, and applies one AdamW update
  per optimizer iteration; separate batched attention-forward PTX kernels now
  cover `[batch, heads, seq, dim]` and `[batch, heads, seq, seq]` layouts for
  QKV split, QK scores, causal mask/scale, SV, and output transpose, with a GPU
  regression proving batch boundaries are preserved; separate batched
  attention-backward PTX kernels now cover SV backward scores/V, causal
  mask/scale backward, QK backward Q/K, output-transpose backward, and QKV-pack
  backward over the same layouts; the tiny training loop now uses those batched
  attention forward/backward kernels in the timed training path, and its
  validation plus standalone checkpoint-eval paths now record one loss per
  `device_batch_size * seq_len` eval batch with the same batched forward
  kernels, while standalone GPU regressions still check each attention
  intermediate against a Python reference; the tiny training and checkpoint-eval
  runtime now consume an 11-field `int64` checkpoint index with state-major
  checkpoint offsets, matching the D24 benchmark checkpoint-index ABI instead
  of the earlier four-field `int32` tiny-only table; standalone checkpoint eval
  now allocates and copies its parameter device buffers by looping over the
  generated parameter-state checkpoint rows rather than spelling out one fixed
  allocation per tiny tensor. The timed training harness copies initial
  parameters from a packed `initial_params_f32.bin` blob and initializes
  accumulated gradients, scratch gradients, WPE reset storage, and AdamW
  moments from a packed `zero_params_f32.bin` blob using checkpoint-index
  parameter offsets/counts. It runs AdamW updates and parameter-gradient
  accumulation by looping over generated parameter-state rows, writes the packed
  checkpoint by looping over the generated checkpoint-index rows, and no longer
  uses fixed CP-row constants or verifier-facing per-tensor final dump files.
  Parameter, accumulated-gradient, scratch-gradient, and AdamW moment device
  pointer slots come from a generated `device_slot_index_i64.bin` manifest
  checked by the CPU verifier. A generated `allocation_plan_i64.bin` manifest
  now combines those slots with per-buffer counts, byte sizes, parameter
  offsets, and checkpoint offsets, and the assembly training loop consumes it
  for persistent parameter, accumulated-gradient, scratch-gradient, and AdamW
  state allocation. The GPU verifiers check output/checkpoint byte sizes plus
  checkpoint index order against the runtime contract before accepting the
  nanochat-style summary fields.
- `tools/gen_benchmark_schedule.py` now exports local nanochat-style schedule
  manifests, including the depth-24 speedrun loop-control fields used for
  target tokens, total batch size, gradient accumulation, validation steps, and
  warmdown, plus D24 topology metadata/rows for tensor IDs, offsets, counts,
  optimizer groups, checkpoint-state expansion, and parameter totals. It also
  emits a D24 `int64` checkpoint index that expands each topology row across
  parameter, AdamW first-moment, and AdamW second-moment states without
  truncating offsets beyond signed 32-bit range, plus a D24
  `device_slot_index_i64.bin` manifest for parameter, accumulated-gradient,
  scratch-gradient, AdamW first-moment, and AdamW second-moment pointer slots,
  and a D24 `allocation_plan_i64.bin` manifest that combines those slots with
  topology counts, byte sizes, parameter offsets, and checkpoint state offsets
  for persistent runtime buffer allocation. It also emits a D24
  `layer_param_index_i64.bin` manifest that maps each transformer layer to its
  Q/K/V/projection, optional value-embedding gate, MLP, optional value-embedding
  table, parameter slots, attention window, and per-layer scalar offsets, plus a
  D24 `activation_workspace_plan_i64.bin` manifest for token/target/loss
  buffers, saved hidden states, and reusable forward/backward workspaces.
  `tests/test_benchmark_schedule_manifest.asm` reads the D24 manifests in
  assembly and verifies the derived loop arithmetic, contiguous topology
  offsets, state-major checkpoint address rows, generated device-slot layout,
  persistent allocation rows, per-layer parameter addressing rows, and
  activation/workspace sizing rows.
- The external training target is the `nanochat` Time-to-GPT-2 leaderboard; see `docs/training_roadmap.md`.
# baremetalchat
