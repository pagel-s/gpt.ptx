# baremetalchat

baremetalchat trains and runs byte-level transformer models in **x86-64 assembly
and PTX**. Assembly handles model preparation, data loading, optimization,
checkpoints and generation. Hand-written GPU kernels run through the NVIDIA
driver.

The [objective](docs/OBJECTIVE.md) defines the current scope and acceptance
criteria. The [workflow guide](docs/workflow.md) covers configuration and data.

## Models

| Profile | Layers | Width | Heads × head width | Context | Parameters |
|---|---:|---:|---:|---:|---:|
| `small` | 4 | 128 | 2 × 64 | 32 | 917,586 |
| `medium` | 6 | 192 | 3 × 64 | 64 | 2,900,114 |
| `custom` | 8 | 256 | 4 × 64 | 128 | 6,684,906 |

`small` and `medium` are presets. `custom` shows a verified configuration selected
with explicit dimensions. The architecture uses RMSNorm, rotary/QK normalization,
causal/windowed attention, ReLU², value embeddings, learned residual scalars,
an untied head and Muon/AdamW. Each of the 256 token IDs represents one byte,
preserving UTF-8 and binary input exactly.

## Requirements

- Linux x86-64, Bash, NASM, GNU binutils/coreutils and `flock`.
- NVIDIA GPU and driver exposing `libcuda.so.1`; kernels target `sm_80+`.
- `strace` for workflow verification.

Set `NASM=/absolute/path/to/nasm` when needed.

## Train and generate

Run from the repository root:

```bash
mkdir -p build/demo
bash build/build_tokens.sh
./build/byte_tokens encode examples/nanochat_local_train.txt build/demo/corpus_i32.bin
printf 'bar' > build/demo/prompt.txt
snapshot="demo_$(date +%s)_$$"

bash build/build_train.sh small 3
D24_DATALOADER_RESET=1 bash build/train.sh small build/demo/corpus_i32.bin
bash build/promote.sh small "$snapshot" 3
bash build/generate.sh small build/demo/prompt.txt 4 "$snapshot"
```

The build fixes the optimizer step count in the executable. Training consumes
int32 token shards; generation writes raw bytes to stdout. Incremental KV decode
handles requests that fit the cache, and replay slides the context for longer
requests. See the [workflow guide](docs/workflow.md) for custom dimensions,
split shards, corpus changes, checkpoint selection and sampling.

## State and checkpoints

Each invocation retains parameters and optimizer moments across its steps.
A subsequent invocation starts fresh optimizer moments and a fresh schedule.
The saved cursor tracks the data position. Named promotions preserve inference
weights and frozen value-embedding tables.

Optimizer output paths are shared across profiles: promote the result before
training another profile. Snapshot names are protected against replacement.
Cross-process optimizer-state recovery remains future work.

## Verification

Exercise preparation, three training steps, promotion and decode/replay on all
three configurations:

```bash
VERIFY_REFERENCE=0 bash build/verify_workflow.sh
```

Independent numerical checks use Python 3 and NumPy:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
bash build/verify_workflow.sh
bash build/verify_backward.sh small
bash build/verify_backward.sh medium
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/verify_backward.sh custom
```

On Linux/RTX 4080, all three workflows passed. Maximum independent logit errors
were `1.64e-7`, `7.15e-7` and `1.79e-6`. F32 backward checks passed 414
finite-difference probes across 138 used parameter tensors, with a 0.2% relative
tolerance. Each tensor receives two directional probes and one sampled
coordinate. [Detailed results](docs/workflow.md#recorded-verification) include
scope and tolerances.

A separate 64-step small-model run reduced loss from `5.535273` to `3.790226`
on a repeated-text corpus. Language quality and long-run convergence need
further evaluation.

Component checks:

These cover plan and parameter tools, optimizer updates, partial matrix tiles,
attention masks and BF16 kernel arithmetic.

```bash
bash tests/test_byte_tokens.sh
bash build/build_test_benchmark_schedule.sh
bash build/build_test_token_shards.sh
bash tests/test_train.sh
bash tests/test_generate.sh
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
bash build/build_test_all_ptx.sh
bash build/build_test_training_primitives.sh
bash build/build_test_muon_training_step.sh
bash build/build_test_attention_tiled.sh
bash build/build_test_mma_matmul.sh
```

## Code map

| Directory | Contents |
|---|---|
| `asm/` | CPU assembly, syscalls and CUDA driver bridge |
| `ptx/` | GPU kernels |
| `build/` | Build scripts, launchers and verification commands |
| `tools/` | Assembly utilities and independent references |
| `tests/` | Runtime assembly and component tests |
| `docs/` | Workflow, data formats and conventions |

`build/schedule` compiles model plans, initialization assets and optimizer
schedules. The runtime, AdamW and Muon build helpers assemble the three model
components. [Coding conventions](docs/conventions.md) describe their interfaces.
