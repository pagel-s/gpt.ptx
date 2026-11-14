# gpt.ptx

gpt.ptx trains and runs byte-level transformer models in **x86-64 assembly
and PTX**. Assembly handles model preparation, data loading, optimization,
checkpoints and generation. Hand-written GPU kernels run through the NVIDIA
driver. The [objective](docs/OBJECTIVE.md) describes the scope and verification;
the [workflow](docs/workflow.md) covers configuration and data.

## Training performance

![Training update times for earlier main and optimized gpt.ptx on an RTX 4080](docs/training-optimization.svg)

At 121.95M parameters, sequence length 1,024 and physical batch four, median
update time fell from **750.18 to 365.10 ms (2.05× throughput)**. At 86.51M
parameters with the same batch and sequence length, it fell from **325.48 to
242.72 ms (1.34×)**. The two versions ended with bit-identical training states
in all ten measured settings.

The baseline is [`72189f5`](https://github.com/pagel-s/gpt.ptx/commit/72189f5b314dcee3fdafbc830ec902ad4423ef2d),
`main` at 05:24 UTC on 14 November 2026. Both versions were timed on that day on
the same RTX 4080, with FP32 and 90 measured updates per version and setting.

[Timings CSV](docs/training-optimization.csv) · [Samples and validation](docs/training-optimization.json) · [Measurement details](docs/training-optimization.md)

## Optimization strategy

The backward pass reuses saved layer inputs in eligible physical batches to
avoid replaying earlier forward blocks. Tiled GPU kernels reduce shared memory
use and improve parallelism in Muon, matrix gradients, and normalization while
preserving the FP32 arithmetic. The runtime falls back to replay when it cannot
reserve memory for the optional cache.

## Earlier training measurements

The figures below retain the earlier PyTorch comparisons and the sequence,
batch, and model size sweeps on [`418b71f`](https://github.com/pagel-s/gpt.ptx/commit/418b71f39d5ba8de99912aab8725080d4a6acd48).

### Training scale on NVIDIA

![Baseline and optimized training scale on NVIDIA](docs/training-baseline.svg)

*Original Assembly/PTX and PyTorch baselines, plus optimized Assembly/PTX across
five matched model sizes. RTX 4080, F32, S128/B1/A1. Tokens/s ↑ higher is better;
update time ↓ lower is better.*

[Original figure](docs/training-performance.svg) ·
[Baseline JSON](docs/training-performance.json) · [CSV](docs/training-performance.csv) ·
[Optimized data](docs/training-comparison.json) · [Benchmark protocol](docs/benchmark.md)

These comparisons use the RTX 4080, F32 with TF32 disabled, and 90 measured
updates per point: three repeats of 30 after 10 warmups. Timings include forward,
backward and both optimizers; reports specify input-transfer boundaries and
exclude preparation, compilation and final checkpoint writes. Builds, checks
and timings share one exclusive lock and CPUs 0–15.

### Parameter scale

![Training performance across parameter counts](docs/training-comparison.svg)

*Five matched model sizes at S128/B1/A1. Assembly/PTX has a lower median update time than compiled PyTorch in 5 of 5 matched settings; throughput ratios range from 1.10× to 2.36×.*

[JSON](docs/training-comparison.json) · [CSV](docs/training-comparison.csv)

### Sequence length

![Training performance across sequence lengths](docs/training-sequence.svg)

*8 layers, width 256, B1/A1. Assembly/PTX has a lower median update time than compiled PyTorch in 7 of 7 matched settings; throughput ratios range from 1.29× to 1.67×.*

### Physical batch

![Training performance across physical batch sizes](docs/training-batch.svg)

*8 layers, width 256; simultaneous sequences with Bdev=B/A1.
Assembly/PTX has a lower median update time than compiled PyTorch in 12 of 12 matched settings; throughput ratios range from 1.09× to 1.47×.*

### Sequence and batch together

![Matched sequence and physical-batch comparisons](docs/training-sequence-batch.svg)

*S128/512/1024 × B1/2/4/8, A1. Each cell shows native throughput divided by
compiled PyTorch throughput at the same geometry. ↑ Higher is better.
Assembly/PTX has a lower median update time than compiled PyTorch in 12 of 12 matched settings; throughput ratios range from 1.09× to 1.47×.*

![Width-512 models across physical batch sizes](docs/training-width512-batch.svg)

*4 layers at S1024 and 16 layers at S512, B1/2/4/8, A1. Initial B8 measurements
appear as separate points. Assembly/PTX has a lower median update time than compiled PyTorch in 8 of 8 matched settings; throughput ratios range from 1.02× to 1.23×.*

[Scaling JSON](docs/training-scaling.json) · [CSV](docs/training-scaling.csv) ·
[Scaling protocol](docs/scaling.md)

### GPT-2-scale models

![Training at GPT-2 scale](docs/gpt2-scale.svg)

*86.51M and 121.95M parameters in this byte architecture; S128/S1024, B1/A1.
Assembly/PTX has a lower median update time than compiled PyTorch in 4 of 4 matched settings; throughput ratios range from 1.12× to 1.22×.*

[JSON](docs/gpt2-scale.json) · [CSV](docs/gpt2-scale.csv) ·
[Model and measurement details](docs/gpt2-scale.md)

Initial overlays contain matched model, sequence, physical-batch and
accumulation settings. [Comparison data](docs/training-initial-comparison.json)
records their coverage and provenance. The final S513/B16 compiled reference fails its unchanged numerical gate; that mode is excluded from timing. Native and eager results remain in the linked scaling report.

### Performance history

![Model-size and largest-model performance history](docs/training-progress.svg)

*Left: model-size scaling. Right: the largest core model across measurements.
Update time ↓ lower is better. Training throughput is 5.2–8.9× the original five-model sweep.*

[Core history JSON](docs/training-progress.json) ·
[Core history CSV](docs/training-progress.csv) ·
[Scaling history JSON](docs/training-scaling-progress.json)

## Training and validation loss

![Training and validation loss versus PyTorch eager](docs/language-convergence.svg)

*Left: training CE as non-overlapping 100-update means. Right: validation CE at
predeclared checkpoints. Native and PyTorch eager compute their own gradients
and updates. CE ↓ lower is better.*

Both implementations complete 24,832 updates of the 6.68M-parameter byte model
on Tiny Shakespeare, processing 12,713,984 training tokens at S128/B4/A1.
Training, validation and test text use disjoint contiguous splits. The model,
initialization, corpus order, schedule and evaluation points are matched.

| Implementation | Initial validation CE ↓ | Best sampled validation CE ↓ | Final validation CE ↓ | Final test CE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Assembly/PTX | 5.5304 | 1.5446 at update 12,416 | 2.0528 | 2.4791 |
| PyTorch eager | 5.5304 | 1.5458 at update 12,416 | 2.0852 | 2.4994 |

CE is in nats per byte. The test split is evaluated once at the fixed final
horizon. Native test CE is 0.0203 nats/byte lower than eager PyTorch and below
the training-unigram baseline of 3.3481. Native validation loss rises after
update 12,416 while training loss continues falling, showing overfitting for
this corpus and budget. These results cover one model, corpus and seed.

The compiled PyTorch quality run stopped at update 11,487 with an internal AOT
Tensor invariant error. Its [partial losses and exact error](docs/language-compiled-failure.json)
are retained. The learning comparison uses the complete eager run; speed
figures measure eager and compiled PyTorch separately.

[Full learning evidence](docs/language-convergence.json) ·
[Validation CSV](docs/language-convergence.csv)

### Numerical validation

The current independent F32 audit records **49 strict passes and 10 exact
reproductions of baseline discrepancies** across 59 cases at unchanged
tolerances. [Current results](docs/training-optimization.json) list each case;
the [earlier audit](docs/final-four-validation.json) retains full tensor reports
for the original 46 cases. Small rounding differences can accumulate through
adaptive updates.
Float64 checks from the same prior state isolate local arithmetic, while matched
held-out runs measure learning under the same data, initialization and budget.
The quality evidence is scoped to this byte-language experiment.

[Earlier numerical results](docs/final-four-validation.json) ·
[Learning evidence](docs/language-convergence.json)

## Requirements and models

- Linux x86-64 with the glibc loader, Bash, NASM, GNU binutils, coreutils and `flock`.
- NVIDIA `sm_80+` GPU and driver, with `libcuda.so` available to the linker and
  `libcuda.so.1` available at runtime.
- `strace` for workflow verification.

Use `export NASM=/absolute/path/to/nasm` when needed.

| Profile | Layers | Width | Heads × head width | Context (bytes) | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small` | 4 | 128 | 2 × 64 | 32 | 917,586 |
| `medium` | 6 | 192 | 3 × 64 | 64 | 2,900,114 |
| Custom example | 8 | 256 | 4 × 64 | 128 | 6,684,906 |
| Larger custom example | 12 | 768 | 12 × 64 | 128 / 1024 | 86,508,434 |
| Larger custom example | 30 | 576 | 9 × 64 | 128 / 1024 | 121,947,818 |

`small` and `medium` are presets. Other names use explicit dimensions. The
architecture uses RMSNorm, rotary/QK normalization, causal/windowed attention,
ReLU², value embeddings, learned residual scalars, an untied head and Muon/AdamW.
Each of the 256 token IDs represents one byte, preserving UTF-8 and binary input.
A UTF-8 character can occupy several bytes.

## Bring text and choose a model

Clone the repository and prepare separate training, validation and test text:

```bash
git clone https://github.com/pagel-s/gpt.ptx.git
cd gpt.ptx
mkdir -p data
bash build/build_tokens.sh
./build/byte_tokens encode /absolute/path/train.txt data/train_i32.bin
./build/byte_tokens encode /absolute/path/validation.txt data/validation_i32.bin
./build/byte_tokens encode /absolute/path/test.txt data/test_i32.bin
```

Extract text fields from JSONL or CSV before encoding. For conversational data,
use consistent role labels and separators in both examples and prompts.

Choose an unused profile name and the model dimensions before building:

```bash
profile=my_model
model=(MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128
       DEVICE_BATCH_SIZE=4 D24_GRAD_ACCUM_STEPS=1 INIT_SEED=42)
env "${model[@]}" bash build/build_train.sh "$profile" 1000
```

This model processes four independent 128-byte sequences: 512 tokens per
optimizer update. For the small preset, use `profile=small` and
`model=(DEVICE_BATCH_SIZE=1 D24_GRAD_ACCUM_STEPS=1 INIT_SEED=42)` before the build.
Device batch and accumulation each support `1..64`; both default to one.
The [workflow](docs/workflow.md) explains supported shapes and corpus-based
budgets. Model geometry and token batch determine the schedule horizon; the
invocation step count selects how many updates to execute.

## Train, resume and evaluate

Train from initial weights, then preserve a named inference snapshot:

```bash
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" data/train_i32.bin
bash build/promote.sh "$profile" after_1000 1000
bash build/evaluate.sh "$profile" data/validation_i32.bin after_1000
```

Continue with the same model, seed, schedule and corpus. The rebuilt executable
sets the number of additional updates; `--resume` restores complete parameters,
optimizer moments, schedule position and the next data cursor. Total completed
updates must fit the prepared schedule horizon:

```bash
env "${model[@]}" bash build/build_train.sh "$profile" 1000
bash build/train.sh "$profile" --resume
bash build/promote.sh "$profile" after_2000 2000
bash build/evaluate.sh "$profile" data/validation_i32.bin after_2000
```

Promotion uses the total completed update count and refuses to overwrite an
existing snapshot name. Promote before training another profile because the
raw optimizer output paths are shared. The atomic training bundle preserves
the last successful invocation through a later interruption. Choose the
invocation step count to set the recovery interval.

Use validation to choose a training budget, then evaluate the reserved test
split for the selected final experiment. Evaluation scores every next-byte
target once and preserves training state:

```bash
bash build/evaluate.sh "$profile" data/test_i32.bin after_2000
```

The [evaluation guide](docs/evaluation.md) describes windows, partial tails and
metrics. Starting without `--resume` creates fresh moments and a fresh schedule
from the selected weights; see [state and recovery](docs/workflow.md#state-and-recovery).

## Generate

```bash
printf 'Your prompt here' > data/prompt.txt
bash build/generate.sh "$profile" data/prompt.txt 128 after_2000 \
  > data/completion.txt
```

Generation writes completion bytes to stdout. The default is greedy selection;
the [workflow](docs/workflow.md#generation) documents sampling. Incremental KV
decode handles requests that fit the cache, and replay slides the context for
longer requests. A model trained with device batches prepares a single-sequence
inference companion automatically.

## Verification

All 34 CPU tests pass. The current [verification results](docs/training-optimization.json)
also cover exact resume at two model sizes and batched training, checkpoint
promotion, and generation across three settings.
[Earlier recovery and evaluation evidence](docs/recovery-evaluation-validation.json)
includes exact uninterrupted/resumed equality across three configurations,
corruption and interruption checks, thirteen independent float64 loss checks
and twenty-four evaluation rejection cases.

Exercise preparation, three training steps, promotion and decode/replay:

```bash
VERIFY_REFERENCE=0 bash build/verify_workflow.sh
```

Independent checks need Python 3 and NumPy:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
bash build/verify_workflow.sh
bash build/verify_backward.sh small
bash build/verify_backward.sh medium
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/verify_backward.sh custom
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

F32 backward verification gives each used tensor two directional probes and
one sampled coordinate, with 0.2% relative tolerance. The
[workflow](docs/workflow.md#verification) explains its scope. Complete independent
training comparisons and their limits appear in the
[current results](docs/training-optimization.json) and the
[earlier numerical report](docs/final-four-validation.json).

Component checks:

```bash
bash tests/test_byte_tokens.sh
bash build/build_test_benchmark_schedule.sh
bash build/build_test_token_shards.sh
bash tests/test_train.sh
bash tests/test_generate.sh
bash build/build_test_all_ptx.sh
bash build/build_test_training_primitives.sh
bash build/build_test_muon_training_step.sh
bash build/build_test_attention_tiled.sh
bash build/build_test_mma_matmul.sh
```

## Code map

| Directory | Contents |
| --- | --- |
| `asm/` | CPU assembly, syscalls and CUDA driver bridge |
| `ptx/` | GPU kernels |
| `build/` | Build scripts, launchers and verification commands |
| `tools/` | Assembly utilities and independent references |
| `tests/` | Runtime assembly and component tests |
| `docs/` | Workflow, evidence, data formats and conventions |

`build/schedule` compiles model plans, initialization assets and optimizer
schedules. The runtime, AdamW and Muon build helpers assemble the three model
components. [Coding conventions](docs/conventions.md) describe their interfaces.
