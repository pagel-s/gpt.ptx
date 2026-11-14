# Workflow

Prepare text, choose a model, train and save its state, resume when needed,
evaluate held-out text, then generate from a named snapshot. Run the examples
from the repository root. They use one 8-layer/width-256 model throughout.

## Set up

Use Linux x86-64 with the glibc loader at `/lib64/ld-linux-x86-64.so.2`, an NVIDIA
`sm_80+` GPU and driver, Bash, NASM, GNU binutils/coreutils and `flock`. Linking
needs `libcuda.so` in the linker's search path; execution needs `libcuda.so.1`
in the runtime library path. Workflow verification also uses `strace`.

```bash
git clone https://github.com/pagel-s/gpt.ptx.git
cd gpt.ptx
bash build/build_tokens.sh
bash build/build_test_cuda_bridge.sh
```

Use `export NASM=/absolute/path/to/nasm` for build helpers, or add NASM's directory to
`PATH` for component tests such as the driver bridge check.

## Prepare a dataset

The byte encoder preserves input bytes and writes flat little-endian int32 token
IDs. Every byte becomes one token in `0..255`. Prepare disjoint training,
validation and test files before encoding:

```bash
mkdir -p data
./build/byte_tokens encode /absolute/path/train.txt data/train_i32.bin
./build/byte_tokens encode /absolute/path/validation.txt data/validation_i32.bin
./build/byte_tokens encode /absolute/path/test.txt data/test_i32.bin
```

For JSONL, CSV or document exports, extract the desired text fields and arrange
examples into a text corpus first. The encoder includes every supplied byte,
including formatting. Use consistent role labels, separators and example
boundaries for conversational data, then use the same format in prompts.

Training reads shards sequentially and wraps around their concatenated stream.
Extraction, shuffling and held-out splitting are preparation steps under your
control. Validation helps choose the training budget; reserve test text for the
final experiment. The supported evaluator scores a finite stream without
training on it. See [token format](tokens.md) and [shards](shards.md).

## Choose a model

| Profile | Layers | Width | Heads × head width | Context (bytes) | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small` | 4 | 128 | 2 × 64 | 32 | 917,586 |
| `medium` | 6 | 192 | 3 × 64 | 64 | 2,900,114 |
| Custom example | 8 | 256 | 4 × 64 | 128 | 6,684,906 |
| Larger custom example | 12 | 768 | 12 × 64 | 128 / 1024 | 86,508,434 |
| Larger custom example | 30 | 576 | 9 × 64 | 128 / 1024 | 121,947,818 |

Context counts bytes; a UTF-8 character can occupy several bytes. Training uses
one GPU. `DEVICE_BATCH_SIZE=1..64` selects simultaneous independent sequences,
and `D24_GRAD_ACCUM_STEPS=1..64` selects device batches per optimizer update.
Both default to one. With sequence length `S`, device batch `B` and accumulation
`A`, tokens per update are `S * B * A`. Gradients are averaged over all contributing
tokens, with separate causal boundaries and positions per sequence. Device
batching uses F32 arithmetic.

Depth must be even within `4..32`, width a multiple of 64 within `64..1024`, and
context within `1..2048`. Device batch times context is at most 65,536 rows.
Head width is 64 and vocabulary size is 256. The derived schedule horizon must
fit `41..2,000,000` updates. Larger configurations need sufficient GPU memory.
The [numerical report](final-four-validation.json) lists tested cases and their
outcomes within these compiler bounds.

The benchmark suite includes the presets, the 8/256 custom example, core
models through 16/512 and the two larger examples at B1 and S128/S1024. The
12/768 model shares GPT-2 Small's depth and width; its byte vocabulary and model
components determine its parameter count. [Scaling](scaling.md) and
[large-model measurements](gpt2-scale.md) describe the matched settings.
Eligible runs cache more forward activations; the runtime recomputes them when
memory is insufficient for that cache.

## Set the training budget and prepare the model

Choose an unused profile name and explicit dimensions. Keep this configuration
for later builds of the same run:

```bash
profile=my_model
steps=1000
context=128
device_batch=4
accumulation=1
model=(MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS="$context"
       DEVICE_BATCH_SIZE="$device_batch" D24_GRAD_ACCUM_STEPS="$accumulation"
       INIT_SEED=42)
env "${model[@]}" bash build/build_train.sh "$profile" "$steps"
```

For a preset, use `profile=small` with context 32, or `profile=medium` with
context 64. Build it without the three explicit geometry variables:

```bash
# Alternative configuration: the small preset.
profile=small
context=32
device_batch=1
accumulation=1
model=(DEVICE_BATCH_SIZE="$device_batch" D24_GRAD_ACCUM_STEPS="$accumulation"
       INIT_SEED=42)
env "${model[@]}" bash build/build_train.sh "$profile" "$steps"
```

Use one configuration for the remaining examples. Profile names may contain
letters, digits and underscores; use distinct names for different geometries.

Approximate passes over the corpus are
`steps * context * device_batch * accumulation / corpus_tokens`. To choose an
invocation budget from a target number of passes, calculate it before building:

```bash
epochs=1
corpus_tokens=$(( $(wc -c < data/train_i32.bin) / 4 ))
tokens_per_update=$((context * device_batch * accumulation))
steps=$(( (epochs * corpus_tokens + tokens_per_update - 1) / tokens_per_update ))
env "${model[@]}" bash build/build_train.sh "$profile" "$steps"
```

The builder rejects a budget beyond the prepared optimizer schedule. Its horizon
is `floor(2 * scaling_parameters / (context * device_batch * accumulation))`,
with 40 warmup updates and a final warmdown region. Model geometry and token
batch determine that schedule. The requested step count selects how many
updates of the prepared schedule this invocation executes.
Inspect `tests/benchmark_schedule/PROFILE_schedule_fields.txt` for the generated
horizon and optimizer fields.

`build/schedule` compiles plans, complete schedules and float assets in CPU
assembly. The runtime, AdamW and Muon helpers assemble the executable components.
`build/train_PROFILE.meta` records the invocation step count, dimensions,
parameter count, device batch, accumulation and actual tokens per update.
Rebuilding selects initial weights for a fresh invocation; `--resume` restores
the saved training bundle when continuing a run.

## Train and save a snapshot

Train the prepared profile, then promote its weights into a new named snapshot:

```bash
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" data/train_i32.bin
completed=$steps
snapshot="after_${completed}"
bash build/promote.sh "$profile" "$snapshot" "$completed"
```

Training prints one `KLOOP_STEP_CE_x1e6` line per optimizer step; divide by one
million for cross-entropy in nats. Final shared optimizer images and the
`BMCNAT01` model/step receipt are written under `tests/benchmark_schedule/`.
Promote before training a different profile because the raw optimizer output
names are shared. Promotion freezes value tables, verifies the completion
receipt and refuses to replace an existing snapshot name.

Up to 16 token shards can be supplied:

```bash
# Alternative fresh run over multiple shards.
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" \
  data/part_01_i32.bin data/part_02_i32.bin
```

Each shard must contain at least one complete int32 token with an ID in
`0..255`. Reads cross shard boundaries and wrap around the combined stream.
Keep shard bytes unchanged when continuing with their saved cursor.

## State and recovery

Every step in one invocation retains parameters, AdamW moments and Muon state.
A completed invocation also publishes a profile-specific
`PROFILE_training_state.bin` bundle containing complete optimizer images,
the completed update count and the next data position. Assembly verifies SHA-256
hashes of the bundle, model plans, optimizer schedule and corpus before recovery.

Rebuild the same configuration to choose the number of additional updates,
then resume. Continue from the variables established above:

```bash
additional_steps=1000
env "${model[@]}" bash build/build_train.sh "$profile" "$additional_steps"
bash build/train.sh "$profile" --resume
completed=$((completed + additional_steps))
snapshot="after_${completed}"
bash build/promote.sh "$profile" "$snapshot" "$completed"
```

The resumed invocation advances the existing schedule. The total completed
updates must fit its prepared horizon. Keep model dimensions, device batch,
accumulation, initialization, shard paths and shard bytes unchanged. Use
`--resume` with `D24_DATALOADER_RESET` unset or zero. Promotion, evaluation and generation can
run between training invocations; the training bundle determines resumed state.

An invocation without `--resume` starts fresh moments and a fresh schedule from
the selected weights. A build selects initial weights; a promotion selects its
saved snapshot. `D24_DATALOADER_RESET=1` resets the data cursor for a fresh run.

The bundle is written to a temporary file, synchronized, renamed and published
before the completion receipt. Failed publication preserves the previous complete
bundle. Recovery occurs at successful invocation boundaries, so choose the
compiled step count to set that interval. The cursor is published after both
final optimizer checkpoints close. After an interruption, resume the last
complete bundle; a successful invocation refreshes the shared optimizer images
and receipt.

## Evaluate held-out text

Score the saved snapshot on validation text:

```bash
bash build/evaluate.sh "$profile" data/validation_i32.bin "$snapshot"
```

The assembly/PTX forward runtime scores every next-byte target exactly once,
including the final partial context window, and prints target count, window
count, mean cross-entropy in nats and bits per byte. A file needs at least two
tokens. Omitting the suffix evaluates the currently selected weights. Evaluation
uses a private single-sequence companion and preserves training state.

Use validation to select the budget, then score the reserved test split for
the final experiment:

```bash
bash build/evaluate.sh "$profile" data/test_i32.bin "$snapshot"
```

The [evaluation guide](evaluation.md) defines window semantics and output fields.
The [learning protocol](#learning-protocol) uses a fixed
full horizon, predeclared validation points and one final test per experiment.

## Generation

Generate from the same named snapshot:

```bash
printf 'Your prompt here' > data/prompt.txt
bash build/generate.sh "$profile" data/prompt.txt 128 "$snapshot" \
  > data/completion.txt
```

Output consists of completion bytes; greedy selection is the default. Enable
sampling explicitly:

```bash
GENERATION_SAMPLE=1 GENERATION_TOP_K=5 \
  GENERATION_TEMPERATURE_MILLI=800 GENERATION_SEED=42 \
  bash build/generate.sh "$profile" data/prompt.txt 128 "$snapshot"
```

Automatic mode uses incremental KV decode when prompt plus requested output
fits the cache, and replay slides the context for longer requests. Set
`GENERATION_MODE=decode` or `replay` to choose a path. Replay masks left padding
from attention. Prompts longer than the context use their most recent
context-length bytes. A request emits up to 4,096 completion bytes.

Models trained with device batches prepare a single-sequence inference companion
automatically. Generation selects the requested snapshot for the invocation and
restores the previous loader, cursor and manifests afterward. Keep the executable,
model plans and snapshot files together for inference.

## Start a fresh corpus

Encode the new text, then build a new profile to preserve the old profile's
bundle and named snapshots. This example starts another 8/256/S128/B4/A1 model:

```bash
./build/byte_tokens encode /absolute/path/new_corpus.txt data/new_i32.bin
profile=new_corpus_model
model=(MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128
       DEVICE_BATCH_SIZE=4 D24_GRAD_ACCUM_STEPS=1 INIT_SEED=42)
env "${model[@]}" bash build/build_train.sh "$profile" "$steps"
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" data/new_i32.bin
```

For a custom name, supply all three explicit geometry variables. To reuse a
preset's dimensions with a new name, specify them explicitly: small is 4/128/32
and medium is 6/192/64. Save any result from the previous profile before starting
another training run, and choose a step count within the new model's horizon.

`D24_DATALOADER_STRIDE` defaults to tokens processed per optimizer update;
`D24_DATALOADER_INIT_CURSOR` defaults to zero. A saved cursor takes precedence
unless a reset is explicit. Changing shard paths or loader configuration requires
a fresh reset. The wrappers serialize shared runtime files with `.runtime.lock`.

## Learning protocol

The published comparison uses the 8/256/S128/B4/A1 model with seed 42:
6,684,906 parameters, 24,832 updates and 12,713,984 training tokens. Tiny
Shakespeare is divided into disjoint contiguous training, validation and test
splits. Native and PyTorch eager start from the same initialization and compute
their own forward passes, gradients and optimizer updates.

Validation runs at updates 0, 2,483, 6,208, 12,416, 18,624 and 24,832. Each
implementation evaluates the test split once at the fixed final horizon.
Native validation/test CE is 2.0528/2.4791 nats per byte; eager PyTorch is
2.0852/2.4994. Native validation CE is lowest at update 12,416 and subsequently
rises while training loss continues falling, showing overfitting for this
corpus and budget. Quality conclusions are limited to one model, corpus and seed.

The compiled quality run stopped at update 11,487 with an internal AOT Tensor
invariant error. [Partial losses and the exact error](language-compiled-failure.json)
remain available. Eager and compiled performance benchmarks use their separately
validated timing protocols.

[Current learning JSON](language-current.json) and [earlier evidence](language-convergence.json)
contain full loss traces, evaluation outcomes, state hashes and provenance;
[CSV](language-convergence.csv) contains
the validation comparison. The figure displays non-overlapping 100-update means
of training CE and the measured validation points. Final test values remain in
the report and table.

## Verification

All 34 CPU tests pass; [current verification](training-optimization.json)
records the checks. [Earlier recovery and evaluation validation](recovery-evaluation-validation.json)
includes three exact uninterrupted/resumed comparisons, corruption and interrupted
publication checks, thirteen independent float64 evaluator comparisons and
twenty-four rejected invalid requests.

The [current independent F32 audit](training-optimization.json) covers 59
cases: 49 strict passes and 10 exact reproductions of baseline discrepancies
under unchanged tolerances. The [earlier numerical report](final-four-validation.json)
retains full gradients, parameters, optimizer-state comparisons and failed
coordinates for its 46 cases. F32 rounding differences can accumulate
through adaptive updates. Float64 checks from identical prior state test local
arithmetic, and held-out experiments measure learning under their stated protocol.

The [README](../README.md#verification) gives dependency and component commands.
`build/verify_workflow.sh` builds the three configurations in isolated working
copies and traces preparation, tokenization, training, promotion and generation.
It checks shard wrap, checkpoint extents and receipts, embedding moments,
decode/replay agreement and state preservation. `VERIFY_REFERENCE=1` includes
independent checks; `VERIFY_REFERENCE=0` runs the native workflow.

For derivatives, use isolated fresh one-step runs:

```bash
bash build/verify_backward.sh small
bash build/verify_backward.sh medium
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/verify_backward.sh custom
```

An independent float64 model recomputes mean causal cross-entropy and central
finite differences. These fresh-step checks recover gradients from AdamW/Muon
first moments. Every used tensor receives two full-array directional probes and
one sampled coordinate; checks also cover absent embedding IDs and unused
parameters. Relative tolerance is 0.2%, with a `2e-9` absolute term and separate
sign/convergence checks. Whole-model verification covers F32; BF16 training and
exhaustive scalar-gradient coverage are unverified.
