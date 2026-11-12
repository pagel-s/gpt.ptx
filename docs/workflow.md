# Workflow

## Set up

Use Linux x86-64 with the glibc loader at `/lib64/ld-linux-x86-64.so.2`, an NVIDIA
`sm_80+` GPU/driver, Bash, NASM, GNU binutils/coreutils and `flock`. Linking needs
`libcuda.so` in the linker's search path; execution needs `libcuda.so.1` in the
runtime library path. Install the matching NVIDIA driver and linker libraries
for your distribution.

Clone with an account that has repository access and run commands from its root:

```bash
git clone https://github.com/pagel-s/baremetalchat.git
cd baremetalchat
bash build/build_tokens.sh
bash build/build_test_cuda_bridge.sh
```

Set `NASM=/absolute/path/to/nasm` for the build helpers, or add NASM's directory
to `PATH` for component tests such as the driver bridge check.

## Prepare a dataset

The byte encoder reads raw text, preserves its UTF-8 bytes and writes flat
little-endian int32 token IDs. Each input byte becomes one token in `0..255`:

```bash
mkdir -p data
./build/byte_tokens encode /absolute/path/train.txt data/train_i32.bin
```

For JSONL, CSV or document exports, extract the desired text fields and arrange
the examples into a text corpus first. The encoder learns every supplied byte,
including formatting. Choose consistent role labels, separators and example
boundaries for conversational data, then use the same format in prompts.

Training reads the shards sequentially and wraps around their concatenated
stream. Dataset extraction, shuffling and held-out splitting are preparation
steps under your control. The supported training command reports training loss;
a held-out evaluation command remains future work.

## Choose a model

| Profile | Layers | Width | Heads × head width | Context (bytes) | Parameters |
|---|---:|---:|---:|---:|---:|
| `small` | 4 | 128 | 2 × 64 | 32 | 917,586 |
| `medium` | 6 | 192 | 3 × 64 | 64 | 2,900,114 |
| `custom` example | 8 | 256 | 4 × 64 | 128 | 6,684,906 |
| 12-layer custom example | 12 | 768 | 12 × 64 | 128 / 1024 | 86,508,434 |
| Near-124M custom example | 30 | 576 | 9 × 64 | 128 / 1024 | 121,947,818 |

Context counts bytes: UTF-8 characters can occupy several bytes. Training uses
one GPU. `DEVICE_BATCH_SIZE=1..64` selects simultaneous independent sequences,
and `D24_GRAD_ACCUM_STEPS=1..64` selects device batches per optimizer update.
Both default to one. With sequence length `S`, device batch `B` and accumulation
`A`, tokens per update are `S * B * A`. Gradients are averaged over all
contributing tokens, with separate causal boundaries and positions per sequence.
Device batching currently uses F32 arithmetic.

Depth must be even and within `4..32`, width a multiple of 64 within `64..1024`,
and context within `1..2048`; device batch times context is at most 65,536 rows.
Head width is 64, vocabulary 256 and the derived
schedule horizon must be within `41..2,000,000` updates. Compiler checks cover these bounds. GPU workflow
coverage includes the two presets and the custom example above: 8 layers, width
256, context 128 and 6,684,906 parameters. The [training benchmark](benchmark.md) also checks 12-layer/width-384 and
16-layer/width-512 configurations at context 128. [Larger-model training checks](gpt2-scale.md) cover the two additional custom
examples at batch one and both listed contexts, including three independent
updates. The 12/768 example shares GPT-2 Small's depth and width; the byte
vocabulary and model components determine its parameter count. Other
configurations need GPU verification and sufficient memory.

Available GPU memory affects large-batch throughput: eligible runs retain more forward activations, and the runtime recomputes them when caching is unavailable.

## Set the training budget

Choose a number of optimizer steps, such as this example budget:

```bash
steps=1000
device_batch=8
accumulation=1
```

Approximate passes over the corpus are
`steps * context_rows * device_batch * accumulation / corpus_tokens`. For a budget based on passes, calculate
`steps` from the encoded shard size:

```bash
context=32                 # match the selected model
device_batch=8             # match DEVICE_BATCH_SIZE at build time
accumulation=1             # match D24_GRAD_ACCUM_STEPS at build time
epochs=1
corpus_tokens=$(( $(wc -c < data/train_i32.bin) / 4 ))
tokens_per_update=$((context * device_batch * accumulation))
steps=$(( (epochs * corpus_tokens + tokens_per_update - 1) / tokens_per_update ))
```

The builder rejects a budget beyond the prepared optimizer schedule. The
schedule horizon is currently
`floor(2 * scaling_parameters / (context_rows * device_batch * accumulation))`, with 40 warmup steps and a final
warmdown region. It is derived from model dimensions. The requested step count
and corpus length determine how much of this schedule the run executes.
Inspect the generated values in
`tests/benchmark_schedule/PROFILE_schedule_fields.txt`.

## Prepare the model

Build a preset with the selected step budget:

```bash
profile=small
DEVICE_BATCH_SIZE="${device_batch:-1}" D24_GRAD_ACCUM_STEPS="${accumulation:-1}" \
  bash build/build_train.sh "$profile" "$steps"
```

For explicit dimensions, set all three geometry variables together and choose
a profile name for that geometry:

```bash
profile=my_model
DEVICE_BATCH_SIZE="${device_batch:-1}" D24_GRAD_ACCUM_STEPS="${accumulation:-1}" \
  MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/build_train.sh "$profile" "$steps"
```

Device batch and accumulation are compiled into the executable. Metadata records
`configured_device_batch_size`, `gradient_accumulation_steps`, per-sequence
`actual_context_rows`, flattened `actual_token_rows` and `actual_tokens_per_step`.
Rebuild to change them. The compiler scales the learning-rate schedule
with the configured token batch and keeps 40 warmup updates. Configurations
whose planned horizon lies outside `41..2,000,000` updates are rejected. Larger
models can require a longer context or greater accumulation; small models with
large token batches can require a shorter context or lower accumulation.

`build/schedule` compiles model plans, complete optimizer schedules and float
assets using CPU assembly. Assembly utilities inspect the plans and initialize
the complete parameter image. `build_runtime.sh`, `build_adamw.sh` and
`build_muon.sh` assemble the three model components. The executable fixes the
step count. Its `build/train_PROFILE.meta` file records the dimensions,
parameter count and actual tokens per step. Rebuilding selects initial weights;
use distinct profile names to keep different geometries and their snapshots.

For a model trained with simultaneous device batches, the first generation
request prepares a single-sequence inference executable. Later requests reuse
it with the selected checkpoint's weights. The training configuration, manifests
and saved data cursor are preserved.

## Train and save a snapshot

Train the prepared profile, save its final weights, and generate a completion:

```bash
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" data/train_i32.bin
snapshot="run_$(date +%s)_$$"
bash build/promote.sh "$profile" "$snapshot" "$steps"

printf 'Your prompt here' > data/prompt.txt
bash build/generate.sh "$profile" data/prompt.txt 128 "$snapshot" \
  > data/completion.txt
```

Training prints one `KLOOP_STEP_CE_x1e6` line per optimizer step; divide the value
by one million for cross-entropy in nats. Final shared optimizer images and the
`BMCNAT01` model/step receipt are written under
`tests/benchmark_schedule/`. Promote before training a different profile because
the optimizer output names are shared. Promotion freezes value tables and
protects existing snapshot names. Generation selects a snapshot for its
invocation and restores the previous loader, cursor and manifests afterward.

Pass up to 16 shards to train from several files:

```bash
D24_DATALOADER_RESET=1 bash build/train.sh "$profile" \
  data/part_01_i32.bin data/part_02_i32.bin
```

Each shard must contain at least one complete little-endian int32 token with an
ID in `0..255`. Reads cross shard boundaries and wrap around the combined stream.

## Change the corpus

Encode a new corpus and select the prepared initial model for a fresh run.
The small profile has depth 4:

```bash
./build/byte_tokens encode /absolute/path/new_corpus.txt data/new_i32.bin
base=tests/benchmark_schedule/small
./build/manifest runtime "${base}_runtime_manifest.bin" 4 \
  '' '' '' '' '' '' '' \
  "${base}_initial_parameters_f32.bin" \
  "${base}_value_embed_lookup_initial_i64.bin"
D24_DATALOADER_RESET=1 bash build/train.sh small data/new_i32.bin
```

For `medium`, use its prefix and depth `6`. The compiled step count stays the
same. Change manifests between invocations; the run and promotion wrappers
serialize access with `.runtime.lock`.

`D24_DATALOADER_STRIDE` defaults to the actual tokens processed per optimizer
step, and `D24_DATALOADER_INIT_CURSOR` defaults to zero. A saved cursor takes
precedence unless `D24_DATALOADER_RESET=1` is explicit. Reset after changing
shard paths or configuration. Keep corpus files unchanged while using their
saved cursor.

## State and recovery

All steps in one invocation share parameters, AdamW moments and Muon state.
Each completed training invocation also publishes a profile-specific
`PROFILE_training_state.bin` bundle. It contains the complete optimizer images,
completed update count and next data position. Assembly validates SHA-256 hashes
of the bundle, model plans, optimizer schedule and corpus before resuming.

Use `--resume` to continue that bundle in a fresh process. Rebuild with the same
model, context, device batch and accumulation to change the number of additional
updates in the next invocation:

```bash
# First 1,000 updates.
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 DEVICE_BATCH_SIZE=4 \
  bash build/build_train.sh custom 1000
D24_DATALOADER_RESET=1 bash build/train.sh custom data/train_i32.bin

# Another 1,000 updates, retaining the complete optimizer and data state.
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 DEVICE_BATCH_SIZE=4 \
  bash build/build_train.sh custom 1000
bash build/train.sh custom --resume
bash build/promote.sh custom after_2000 2000
```

The resumed invocation advances the existing schedule. The total completed
updates must fit its prepared horizon. Keep shard paths, shard bytes and model
configuration unchanged. Promotion and generation can run between training
invocations; the training bundle determines the resumed state.

An invocation without `--resume` starts fresh moments and a fresh schedule from
the selected inference weights. Building selects initial weights, and promotion
selects a saved snapshot. `D24_DATALOADER_RESET=1` explicitly resets the data
position for a fresh run. Named promotions preserve inference weights.

The training bundle is written to a temporary file, synchronized, renamed and
published before the completion receipt. A failed publication preserves the
previous complete bundle. Recovery occurs at successful invocation boundaries;
choose the compiled step count to set the checkpoint interval.

The cursor is atomically published after both final optimizer checkpoints close.
Promotion requires a matching completion receipt and model-specific file extents.
After a failed invocation, resume the last complete training bundle. A successful
invocation refreshes the shared checkpoint images and completion receipt.

## Evaluate held-out text

Keep validation and test text separate from the training corpus, then encode
and score it:

```bash
./build/byte_tokens encode data/validation.txt data/validation_i32.bin
bash build/evaluate.sh custom data/validation_i32.bin after_2000
```

The assembly/PTX forward runtime scores every next-byte target once, including
the final partial context window, and prints cross entropy in nats and bits per
byte. Evaluation uses a private single-sequence companion and preserves the
training state. The [evaluation guide](evaluation.md) describes window semantics
and the result format.

Keep the prepared executable, model plans and snapshot files together for
inference. A portable model package remains future work. The recorded checks
establish numerical correctness and fitting on a tiny repeated-text corpus;
long-run convergence and language quality need evaluation on representative data.

## Generation

Generation writes raw bytes to stdout and defaults to greedy selection.
Configure sampling with:

```bash
GENERATION_SAMPLE=1 GENERATION_TOP_K=5 \
  GENERATION_TEMPERATURE_MILLI=800 GENERATION_SEED=42 \
  bash build/generate.sh "$profile" data/prompt.txt 128 "$snapshot"
```

Automatic mode uses incremental KV decode when prompt plus requested output
fits the cache, and replay slides the context for longer requests. Set
`GENERATION_MODE=decode` or `replay` to select a path. Replay masks left padding
from attention, preserving prompt semantics for fitting requests. A prompt that
exceeds the context uses its most recent context-length bytes. Generation emits
the requested completion bytes, up to 4096 per invocation.

## Verification

The [README verification section](../README.md#verification) describes dependency
setup and commands. `build/verify_workflow.sh` builds all three configurations in
an isolated working copy and traces preparation, tokenization, training,
promotion and generation. It checks shard wrap, checkpoint extents and receipts,
embedding moments, decode/replay agreement and preserved training state during
generation. `VERIFY_REFERENCE=1` adds independent post-run numerical checks;
`VERIFY_REFERENCE=0` runs the GPU workflow by itself. Reports are retained.

For training derivatives, use isolated fresh one-step runs:

```bash
bash build/verify_backward.sh small
bash build/verify_backward.sh medium
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/verify_backward.sh custom
```

After training, an independent float64 model recomputes mean causal
cross-entropy and central finite differences. Raw gradients are recovered from
fresh AdamW/Muon first moments. Every used tensor receives two full-array
directional probes and one sampled coordinate. Checks also cover absent
embedding IDs and unused parameters. The relative tolerance is 0.2%, with a
`2e-9` absolute term and separate sign/convergence checks. Whole-model coverage
currently uses F32; BF16 and exhaustive scalar-gradient coverage require
additional verification.

## Recorded verification

Current performance source `3285b90` follows PR21 merge `c26e927`.
Source `3285b90` passes 34 CPU tests, 17 fully independent training cases and 3 B3/A2/K3 production workflows through promotion, decode/replay and independent logits. Seven paired K41 comparisons preserve complete gradients and optimizer
state; the independent coverage includes 4/1024/S2048/B2/K1 and
16/512/S2048/B1/K1, plus 16/512/S512/B8/K1. The inherited strict `8/256/S256/B8/A1/K3` failure remains recorded: four gradient and nine parameter elements exceed unchanged tolerances, with byte-identical native states and losses against the retained control. It is excluded from positive counts.
At `8/256/S513/B16`, the compiled PyTorch reference fails the unchanged gradient gate in fifteen tensors, so its timing is excluded. Native prechecks, the eager reference and the separate fully independent native training case pass; native and eager timings remain available.
[Follow-up validation](batch-followup-validation.json) records the current checks and
[scaling](scaling.md) separates current measurements from earlier evidence.

At the first-five milestone, performance source `7eb16b2` passed 34 CPU tests, three B3/A2/K3
production workflows and fourteen fully independent training checks. Seven paired
41-update comparisons preserve exact native gradients and optimizer states.
An inherited strict `8/256/S256/B8/A1/K3` failure remains recorded with unchanged
tolerances. [Optimization validation](batch-optimization-validation.json) includes
all final checks, the failed control comparison and complete external harnesses.
The scaling report retains earlier results alongside current measurements.

The current promotion wrapper reads plan records one qword at a time, supporting
coreutils implementations that split long formatted rows at internal buffers.
The portability fix passes 28 parser checks and an actual 16-layer/width-512
trained-checkpoint promotion with identical frozen assets and training states;
[optimization validation](batch-optimization-validation.json) retains the evidence.

Hardening source `3bd80c0` passes all 32 CPU tests, three A8/K3 workflows,
five model-size K1 gates and five fully independent K3 cases. The
[hardening report](hardening.md) records expanded short/wide geometry coverage,
failure injection, paired regression measurements and unresolved wide-model
numerical limits.

Earlier performance revision `d994d5b` passed all three production workflows
with accumulation eight, three optimizer updates, cursor wrap, checkpoint
promotion, decode/replay and process traces. Maximum independent logit errors
were `1.93715e-7` for small, `8.9407e-7` for medium and `2.14577e-6` for custom.
Independent three-update loss, full-gradient and complete optimizer-state
comparisons also passed at `4/128/S37/A3`, `8/256/S513/A2`,
`8/256/S2048/A1` and `8/256/S512/A8`. All 32 CPU tests passed on the combined source.
The [scaling report](scaling.md) retains these historical results alongside the current measurements.

On 2026-11-11, Linux/RTX 4080 passed all three workflows at revision `8ec36f0`:

| Model | Parameters | Tokens/step | Steps | Max independent logit error |
|---|---:|---:|---:|---:|
| small | 917,586 | 32 | 3 | `1.63913e-7` |
| medium | 2,900,114 | 64 | 3 | `7.15256e-7` |
| custom (8/256/128) | 6,684,906 | 128 | 3 | `1.78814e-6` |

Maximum decode/replay logit difference was `3e-7`. The F32 backward gates also
passed:

| Model | Used tensors | Probes | Training CE | Float64 CE | Worst relative gradient error |
|---|---:|---:|---:|---:|---:|
| small | 32 | 96 | `5.562215805` | `5.562216170` | `0.0131%` |
| medium | 46 | 138 | `5.608165741` | `5.608165792` | `0.0224%` |
| custom (8/256/128) | 60 | 180 | `5.678632259` | `5.678632508` | `0.0202%` |

A separate small-model run trained for 64 steps on four repetitions of
`baremetal chat.\n`. Mean CE fell from `5.535273` to `3.790226` (31.53%). It
promoted the checkpoint and generated 16 tokens. Decode and replay produced
identical IDs, with maximum logit differences of `2.38e-7` between engines and
`7.15e-7` against the independent reference. Language quality and long-run
convergence remain future evaluation work.
