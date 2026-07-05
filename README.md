# baremetalchat

A nanoGPT / nanochat-style transformer that **trains and runs inference in pure
x86-64 assembly and PTX** — no PyTorch, no CUDA C++, no C runtime in the hot
path. The model's forward pass, backward pass, optimizers, data loading, loss,
and autoregressive generation all execute as hand-written NASM driving PTX
kernels JIT-compiled through `libcuda`. Python is used only offline — to
tokenize text, write path-only launch manifests, and independently verify every
result against a NumPy reference.

It targets a single RTX 4080-class GPU and a reduced (but real) nanochat
architecture: RMSNorm, rotary embeddings, ReLU² MLP, value-embedding residual
gates, an untied head, and Muon + AdamW optimizers.

## Why

It's a systems study: what does a modern LLM training/inference stack look like
when you strip away every framework and write it directly against the syscall
ABI and the GPU driver? The answer is surprisingly tractable — and every layer
stays inspectable, because there's nothing between the assembly and the
hardware.

## What works

- **Training** — full-window forward + backward over the 12-layer nanochat
  block, Muon (matrix params) and AdamW (embeddings, head, scalars) optimizers,
  gradient accumulation across microsteps, and a checkpoint/promotion pipeline.
  Runs at the full 1024-token GPT-2 context width.
- **Loss & eval** — in-runtime mean cross-entropy over the window, plus a
  held-out validation pass averaged over multiple val windows.
- **Generation** — in-runtime top-k / temperature sampling and an **incremental
  KV-cache decode** path (prefill once, one single-row forward per new token).
- **Tensor cores** — `wmma` bf16 matmul kernels (fp32 accumulation): a
  one-warp-per-tile kernel ~9.5× over the scalar tiled kernel, and an
  A-stationary register-blocked variant ~12.9× over scalar (each warp reuses
  one A fragment across four output column-tiles). Wired into the bf16 LM-head
  forward.
- **Data** — a runtime-owned dataloader with a global cursor that rotates across
  **multiple token shards**, straddling shard boundaries.
- **Lean mode** — skips verification-only probe writes for faster training
  steps, with the gradient image proven byte-identical to the verified path.

## How it's structured

```
asm/        Syscall + libcuda wrappers, shared includes (SysV ABI, ELF64)
ptx/        kernels.ptx — every GPU kernel (matmul, attention, norms, rotary,
            optimizers, embedding, loss, wmma tensor-core matmul, …)
tools/      Python: offline tokenization, launch-manifest writers, and one
            independent reference checker per subsystem
tests/      *.asm — the runtimes and per-subsystem test harnesses
build/      Shell scripts that assemble, link, run, and check each test
docs/       Design notes and the runtime-migration plan
examples/   Small example training text / token fixtures
```

The launcher hands the runtime **paths only** through binary manifests; the
runtime owns all numerical work (data materialization, forward/backward,
optimizers, loss, generation, cursor advancement). This keeps a hard line
between orchestration (Python) and computation (assembly + PTX).

## Requirements

- Linux x86-64, NASM, `ld`, an NVIDIA GPU with `libcuda.so.1` (PTX target sm_80+
  for the tensor-core kernel; the driver JITs to your GPU).
- A Python venv at `.venv/` with NumPy, used only for tokenization and the
  reference checkers.

## Quickstart

```bash
# Confirm the GPU / libcuda path is visible
./.venv/bin/python tools/asm_tiny_cli.py cuda-check

# End-to-end local gate: schedule → train step → carry → infer → prompt
bash build/build_test_nanochat_local_gpt2_flow.sh

# A single verified training step at a chosen context width
BENCHMARK_PREFIX=nanochat_4080_local_gpt2_ctx8 \
  bash build/build_test_d24_runtime_plan_skeleton.sh

# Tensor-core matmul: correctness check + throughput benchmark
bash build/build_test_mma_matmul.sh

# Generate with incremental KV-cache decode (greedy or sampled)
./.venv/bin/python tools/asm_tiny_cli.py nanochat-generate --kv-decode \
  --benchmark-prefix nanochat_4080_local_gpt2_seq768 --tokenizer gpt2 \
  --prompt "hello" --max-new-tokens 40 --sample --top-k 5
```

`nanochat-local-status` prints the reduced profile, data capacity, latest
trained checkpoint, and the exact next train/infer/generate commands.

## Verification

Every subsystem ships a runnable test, and the runtime's outputs are checked
against an **independent NumPy reference** — the reference never reads the
assembly's numbers, it recomputes them. The tiled and tensor-core matmuls are
verified bit-identical / within tensor-core tolerance to a plain reference;
gradients are checked stage-by-stage through the full backward; the KV-decode
logits are checked against a from-scratch growing-context forward. Correctness
over cleverness — if a subsystem can't be verified, it isn't done.

## Status & scope

This is a **local, single-GPU, reduced-size** realization of the full nanochat
Time-to-GPT-2 direction — the small profiles exist to shake out the assembly/PTX
schedule, data, frontier, and memory machinery before scaling up. Training is
FP32-first with bf16 tensor-core paths landing incrementally.

Known next steps: threading the tensor-core matmul through every per-layer
forward and the backward (the LM-head forward is done and verified), and a
resident multi-step loop that keeps parameters and optimizer state on-device
across steps to remove the per-step checkpoint round-trip.

## A note on this machine

Developed on WSL2. GPU compute works; `cuda-gdb` exception-catching works once
the NVIDIA GPU debug interface is enabled from the Windows host
(`HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger\EnableInterface = 1`, via the
CUDA Toolkit's `EnableDebuggerInterface.bat`). `compute-sanitizer` memcheck is
still unsupported under WSL2, so faults are diagnosed with cuda-gdb rather than
memcheck.
