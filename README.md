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

- Linux x86-64 with the glibc loader, Bash, NASM, GNU binutils, coreutils and `flock`.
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

Continue a completed training run with `bash build/train.sh "$profile" --resume`.
Rebuild the same profile to change the number of additional steps. The training
bundle preserves parameters, optimizer moments, schedule position and data cursor.
Promotion uses the total completed update count.

Score held-out text with the selected model or a named snapshot:

```bash
./build/byte_tokens encode data/validation.txt data/validation_i32.bin
bash build/evaluate.sh "$profile" data/validation_i32.bin "$snapshot"
```

The [evaluation guide](docs/evaluation.md) describes context windows, partial
tails and cross-entropy metrics.

## Training performance

RTX 4080, F32, context 128 bytes, device batch one and accumulation one.
Recorded source `3285b90` covers five model sizes from 0.92M to 51.64M parameters.
Training timings include forward, backward and both optimizers, excluding data
preparation, setup, compilation and final checkpoint writes. Each point retains ninety samples;
builds, validation and timing share one exclusive lock and CPUs 0–15.

Assembly/PTX has lower median latency in 5 of 5 model sizes,
with 1.091–2.357× compiled PyTorch's throughput.

![Current training performance comparison](docs/training-comparison.svg)

[GPT-2-scale checks](docs/gpt2-scale.md) add 12 layers/width 768 (86.51M
parameters with this byte architecture) and 30 layers/width 576 (121.95M).
At contexts 128 and 1,024, batch one, Assembly/PTX measures 1.12–1.18× compiled
PyTorch's throughput. All eight independent one- and three-update checks pass.
Each implementation retains ninety timing samples per setting.

![Training at GPT-2 scale](docs/gpt2-scale.svg)

The 8-layer/width-256 model has lower native latency at 7 of 7
batch-one sequence lengths. At context 2,048, update times are 16.21 ms
versus compiled PyTorch's 23.46 ms.

![Training performance across sequence lengths](docs/training-sequence.svg)

Current batch curves use simultaneous `Bdev=N,A=1` in both implementations,
with independent causal boundaries and the same mean token-loss objective.
Assembly/PTX has lower medians in 9 of 9 width-256 batch settings.
The separate 4-layer/width-512 model at S1024/B8 takes 61.17 ms
versus 58.28 ms, a remaining 5.0% native latency gap.
The [scaling report](docs/scaling.md) also keeps 8/256/S513/B16 and
16/512/S512/B8 separate from the default curves; native latency is lower in
0 of the 2 additional configurations with valid compiled timings.
At `8/256/S513/B16`, the compiled PyTorch reference fails the unchanged gradient gate in fifteen tensors, so its timing is excluded. Native prechecks, the eager reference and the separate fully independent native training case pass; native and eager timings remain available.

![Training performance across effective batch sizes](docs/training-batch.svg)

One further Astra Ultra context evaluated 5 candidates and selected 4 assembly/PTX commits after the first 5 contexts selected 17 of 25 candidates.
The 7 paired 41-update comparisons against `c26e927` measure 1.003–1.204× throughput and preserve all four native gradient/optimizer images byte for byte. Small differences remain subject to timing variability.
The [scaling report](docs/scaling.md) distinguishes current device batching from
historical `Bdev=1,A=N` accumulation and retains each measured setting.
The model-size history spans 5.214–9.169× the original native throughput.

![Training performance improvement over time](docs/training-progress.svg)

Subsequent [activation cache optimizations](docs/cache-optimization.md) reduce
the paired width-512 update times while preserving complete native states.
Their raw samples and validation are recorded separately from the matched
PyTorch figures above.

The new complete native inference comparison is incremental from `c26e927` to
`3285b90`: the four requests measure 0.978–1.014× throughput. Every
token/logit output matches bit for bit; short independent F32 and generation-BF16
checks pass. [Current inference samples](docs/inference-comparison.json) retain
one warmup and five alternating measured repetitions per revision.

At the earlier `7eb16b2` milestone, the two context-512 requests measured
1.31–1.32× throughput and the context-2,048 request 2.18× against `bee6122`;
the short context-37 request measured 0.96×. Its initial-weight results remain in
the unchanged [first-five report](docs/batch-optimization-validation.json).

Source `3285b90` passes 34 CPU tests, 17 fully independent training cases and 3 B3/A2/K3 production workflows through promotion, decode/replay and independent logits.
The inherited strict `8/256/S256/B8/A1/K3` failure remains recorded: four gradient and nine parameter elements exceed unchanged tolerances, with byte-identical native states and losses against the retained control. It is excluded from positive counts.
[Follow-up validation](docs/batch-followup-validation.json) records this context;
the [history](docs/performance-history.md) retains earlier candidates and limits.
Held-out language quality and long-run convergence remain unmeasured.

The original comparison at revision `f81e78d` is retained below. Compiled
PyTorch was 2.1–6.9× faster in that initial sweep.

![Original training performance comparison](docs/training-performance.svg)

[Original measurements and reproduction commands](docs/benchmark.md)
describe the matched model, optimizer and timing boundaries.

## State and checkpoints

Each invocation retains parameters and optimizer moments across its steps.
Each successful invocation publishes a profile-specific training bundle with
complete parameters, moments, schedule position and next data cursor.
`--resume` continues that state in a fresh process. SHA-256 validates model,
schedule, corpus and checkpoint contents before recovery.

An invocation without `--resume` starts fresh moments and a fresh schedule from
the selected weights. Building selects initial weights; promotion selects a
named snapshot. Named promotions preserve inference weights and frozen
value-embedding tables.

Optimizer output paths are shared across profiles: promote the result before
training another profile. Snapshot names are protected against replacement.
The atomic training bundle preserves the last successful invocation when a later
run is interrupted. Rebuild with a chosen step count to set the recovery interval.

Training uses one GPU with configurable device batches and accumulation.
Held-out evaluation uses the assembly/PTX forward runtime and preserves training
state. [Recovery and evaluation validation](docs/recovery-evaluation-validation.json)
records exact uninterrupted/resumed equality across three configurations,
corruption and interruption recovery, thirteen independent float64 loss checks,
and twenty-four evaluation rejection cases.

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

At earlier source `37387ef` on Linux/RTX 4080, all three A8 workflows passed.
Maximum independent logit errors were `1.94e-7`, `8.94e-7` and `2.15e-6`
with accumulation eight.

The recorded F32 backward checks passed 414 finite-difference probes across 138 used parameter tensors, with a 0.2% relative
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
