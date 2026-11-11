# baremetalchat

baremetalchat trains and runs byte-level transformer models in **x86-64 assembly
and PTX**. Assembly handles model preparation, data loading, optimization,
checkpoints and generation. Hand-written GPU kernels run through the NVIDIA
driver.

The [objective](docs/OBJECTIVE.md) defines the current scope and acceptance
criteria. The [workflow guide](docs/workflow.md) covers configuration and data.

## Models

| Profile | Layers | Width | Heads × head width | Context (bytes) | Parameters |
|---|---:|---:|---:|---:|---:|
| `small` | 4 | 128 | 2 × 64 | 32 | 917,586 |
| `medium` | 6 | 192 | 3 × 64 | 64 | 2,900,114 |
| `custom` | 8 | 256 | 4 × 64 | 128 | 6,684,906 |

`small` and `medium` are presets. `custom` shows a verified configuration selected
with explicit dimensions. The architecture uses RMSNorm, rotary/QK normalization,
causal/windowed attention, ReLU², value embeddings, learned residual scalars,
an untied head and Muon/AdamW. Each of the 256 token IDs represents one byte,
preserving UTF-8 and binary input exactly. Context length counts bytes; a UTF-8
character can occupy several bytes.

## Requirements

- Linux x86-64 with the glibc loader, Bash, NASM, GNU binutils/coreutils and `flock`.
- NVIDIA `sm_80+` GPU and driver, with `libcuda.so` available to the linker and
  `libcuda.so.1` available at runtime.
- `strace` for workflow verification.

Set `NASM=/absolute/path/to/nasm` when needed.

## Train and generate

Clone the repository with an account that has access, then prepare your text:

```bash
git clone https://github.com/pagel-s/baremetalchat.git
cd baremetalchat
mkdir -p data
bash build/build_tokens.sh
./build/byte_tokens encode /absolute/path/train.txt data/train_i32.bin
```

The encoder reads the file's bytes. For JSONL or CSV, extract the text fields
and format examples first. For conversations, use consistent role labels and
separators in the corpus and prompts.

Choose a profile and step budget, train, then save a named inference snapshot:

```bash
profile=small
steps=1000
snapshot="run_$(date +%s)_$$"

bash build/build_train.sh "$profile" "$steps"
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" data/train_i32.bin
bash build/promote.sh "$profile" "$snapshot" "$steps"

printf 'Your prompt here' > data/prompt.txt
bash build/generate.sh "$profile" data/prompt.txt 128 "$snapshot" \
  > data/completion.txt
```

`1000` is an example budget. By default, each step processes one context window;
`small` consumes 32 bytes per step. The build fixes the step count in the executable.
The [workflow guide](docs/workflow.md) explains corpus-based budgets, custom
dimensions, shard input, schedules and sampling. Generation writes completion
bytes to stdout. Incremental KV decode handles requests that fit the cache,
and replay slides the context for longer requests.

For the 8-layer, width-256 model, set `profile=custom` and use this build command
before the same training, promotion and generation commands:

```bash
profile=custom
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/build_train.sh "$profile" "$steps"
```

Set simultaneous device batch and gradient accumulation when building:

```bash
DEVICE_BATCH_SIZE=8 D24_GRAD_ACCUM_STEPS=1 MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/build_train.sh "$profile" "$steps"
```

This processes eight independent 128-byte contexts together: 1,024 tokens per
optimizer update. `DEVICE_BATCH_SIZE=1..64` sets simultaneous sequences;
`D24_GRAD_ACCUM_STEPS=1..64` sets device batches per update. Both default to one.
Gradients are averaged over all contributing tokens. The schedule and default
data stride use `context × device batch × accumulation`. Generation prepares
a single-sequence inference executable for the selected checkpoint automatically.

## Training performance

RTX 4080, F32, context 128 bytes and batch one. The five model sizes span 0.92M
to 51.64M parameters. Timings cover forward, backward and both optimizer updates;
data preparation, setup, compilation and final checkpoint writes are excluded.

**Assembly/PTX has lower update latency than compiled PyTorch on all five model
sizes and all seven batch-one sequence lengths tested.** At context 128 it
provides 1.08–2.19× the compiled reference's throughput. Both references were
rerun with exclusive GPU access and CPUs 0–15.

![Current training performance comparison](docs/training-comparison.svg)

Sequence and effective-batch sweeps use the 8-layer, width-256 model. At context
2,048, assembly/PTX takes 17.48 ms per update versus compiled PyTorch's 24.22 ms,
about 39% more tokens per second.

![Training performance across sequence lengths](docs/training-sequence.svg)

Effective batch counts independent contexts contributing to one optimizer
update. Both implementations process these sequences in a simultaneous device
batch and average the same token-loss objective over the same contributing tokens.

At batch eight and context 128, update times are 9.85 ms versus compiled
PyTorch's 11.11 ms. At context 512 they are 22.66 ms versus 21.75 ms, a remaining
4.2% latency gap. Dashed curves retain the preceding accumulation measurements:
20.35 ms and 30.78 ms respectively. Small differences remain subject to timing
variability.

![Training performance across effective batch sizes](docs/training-batch.svg)

[Scaling measurements and conditions](docs/scaling.md) include raw samples,
throughput and numerical checks. Every point retains ninety samples. All builds,
validation and timing share one exclusive resource lock. Quality evidence covers
numerical parity and complete training-to-generation workflows; held-out
language-quality evaluation remains future work.

Thirty-nine optimization contexts improved assembly/PTX throughput by
**5.2–9.0× against its original implementation**, reducing model-size step times
from 10.97–335.63 ms to 2.10–37.46 ms. The history plot retains every milestone
and the original PyTorch reference:

![Training performance improvement over time](docs/training-progress.svg)

The preceding ten contexts used at most five candidates each. Their combined paired
checks increased throughput about 58% at context 2,048 and 18% at context 512
with effective batch eight. That source passes 32 CPU tests, three production
workflows, thirteen independent numerical checks and three byte-exact 41-update
comparisons. [Optimization history](docs/performance-history.md) records source
revisions, rejected candidates, known numerical limits and all raw timing
samples. Short-model timing variability remains documented.

Simultaneous batching passes 34 CPU tests, 77 attention component checks, nine
fully independent training comparisons and three production workflows at device
batch three with accumulation two. Checkpoint promotion and both inference modes
pass independent logit checks. [Batching validation](docs/batching-validation.json)
records these checks and the supported numerical scope.

The original comparison at revision `f81e78d` is retained below. Compiled
PyTorch was 2.1–6.9× faster in that initial sweep.

![Original training performance comparison](docs/training-performance.svg)

[Original measurements and reproduction commands](docs/benchmark.md)
describe the matched model, optimizer and timing boundaries.

## State and checkpoints

Each invocation retains parameters and optimizer moments across its steps.
A subsequent invocation starts fresh optimizer moments and a fresh schedule
from the currently selected weights. Building selects initial weights;
promotion selects a named snapshot. The saved cursor tracks the data position.
Named promotions preserve inference weights and frozen value-embedding tables.

Optimizer output paths are shared across profiles: promote the result before
training another profile. Snapshot names are protected against replacement.
Cross-process optimizer-state recovery remains future work.

Training uses one GPU, device batch size one and configurable accumulation.
Held-out evaluation,
periodic recovery checkpoints and long-run language-quality measurements remain
areas for development.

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
were `1.94e-7`, `8.94e-7` and `2.15e-6` with accumulation eight. F32 backward checks passed 414
finite-difference probes across 138 used parameter tensors, with a 0.2% relative
tolerance. Each tensor receives two directional probes and one sampled
coordinate. [Detailed results](docs/workflow.md#recorded-verification) include
scope and tolerances.

A separate 64-step small-model run reduced loss from `5.535273` to `3.790226`
on a repeated-text corpus. Language quality and long-run convergence need
further evaluation.

The [hardening report](docs/hardening.md) records failure-path checks, expanded
shape coverage and explicit wide-model numerical limits.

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
