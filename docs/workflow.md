# Workflow

Run commands from the repository root on Linux x86-64 with an NVIDIA `sm_80+`
GPU/driver, Bash, NASM, GNU binutils/coreutils and `flock`. The driver exposes
`libcuda.so.1` to the linker and runtime. Check the driver bridge with:

```bash
bash build/build_test_cuda_bridge.sh
```

Set `NASM=/absolute/path/to/nasm` for the build helpers, or add NASM's directory
to `PATH` for component tests.

## Preparation

```bash
bash build/build_tokens.sh
bash build/build_train.sh small 3
bash build/build_train.sh medium 3
```

`build/schedule` compiles model plans, complete optimizer schedules and float
assets using CPU assembly. Assembly utilities inspect the plans and initialize
the complete parameter image. `build_runtime.sh`, `build_adamw.sh` and
`build_muon.sh` assemble the three model components. The executable fixes the
outer-step count; rebuild to change it. Its `.meta` file records actual dimensions
and processed token count.

| Profile | Layers | Width | Head width | Context | Vocabulary |
|---|---:|---:|---:|---:|---:|
| `small` | 4 | 128 | 64 | 32 | 256 bytes |
| `medium` | 6 | 192 | 64 | 64 | 256 bytes |

Set all three geometry variables together for a custom model:

```bash
MODEL_DEPTH=8 MODEL_DIM=256 CONTEXT_ROWS=128 \
  bash build/build_train.sh custom 3
```

Depth must be even and within `4..32`, width a multiple of 64 within `64..1024`,
and context within `1..2048`. Head width is 64, vocabulary 256 and the schedule
limit two million iterations. Compiler checks cover these bounds. GPU workflow
coverage includes the two presets and the custom example above: 8 layers, width
256, context 128 and 6,684,906 parameters. Larger configurations need GPU
verification and sufficient memory.

## Train with shards

Encode the included text and split it into two int32 shards:

```bash
mkdir -p build/demo
./build/byte_tokens encode examples/nanochat_local_train.txt build/demo/all_i32.bin
dd if=build/demo/all_i32.bin of=build/demo/a_i32.bin bs=4 count=100 status=none
dd if=build/demo/all_i32.bin of=build/demo/b_i32.bin bs=4 skip=100 status=none
printf 'bar' > build/demo/prompt.txt
snapshot="demo_$(date +%s)_$$"

for profile in small medium; do
  bash build/build_train.sh "$profile" 3
  D24_DATALOADER_RESET=1 bash build/train.sh "$profile" \
    build/demo/a_i32.bin build/demo/b_i32.bin
  bash build/promote.sh "$profile" "$snapshot" 3
  bash build/generate.sh "$profile" build/demo/prompt.txt 4 "$snapshot" \
    >"build/demo/${profile}_generated.bin"
done
```

Each shard contains complete little-endian int32 tokens and at least one token.
Reads cross shard boundaries and wrap around the concatenated stream. Token IDs
must lie within `0..255` for these byte models.

Training prints one `KLOOP_STEP_CE_x1e6` line per optimizer step. Final shared
optimizer images and the `BMCNAT01` model/step receipt are written under
`tests/benchmark_schedule/`. Promote before training a different profile because
the optimizer output names are shared. Promotion freezes value tables and
protects existing snapshot names. Generation selects a snapshot for its
invocation and restores the previous loader, cursor and manifests afterward.

## Change the corpus

Encode a new corpus and select the prepared initial model for a fresh run.
The small profile has depth 4:

```bash
./build/byte_tokens encode /absolute/path/new_corpus.txt build/demo/new_i32.bin
base=tests/benchmark_schedule/small
./build/manifest runtime "${base}_runtime_manifest.bin" 4 \
  '' '' '' '' '' '' '' \
  "${base}_initial_parameters_f32.bin" \
  "${base}_value_embed_lookup_initial_i64.bin"
D24_DATALOADER_RESET=1 bash build/train.sh small build/demo/new_i32.bin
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
Each new invocation starts fresh optimizer moments and restarts its schedule.
The saved cursor tracks data position; named promotions preserve inference
weights. Cross-process optimizer-state recovery remains future work.

The cursor is atomically published after both final optimizer checkpoints close.
Promotion requires a matching completion receipt and model-specific file extents.
After a failed run, keep its output isolated and rebuild for a fresh attempt;
checkpoint file writes can be partial.

## Generation

Generation writes raw bytes to stdout and defaults to greedy selection.
Configure sampling with:

```bash
GENERATION_SAMPLE=1 GENERATION_TOP_K=5 \
  GENERATION_TEMPERATURE_MILLI=800 GENERATION_SEED=42 \
  bash build/generate.sh small build/demo/prompt.txt 4 "$snapshot"
```

Automatic mode uses incremental KV decode when prompt plus requested output
fits the cache, and replay slides the context for longer requests. Set
`GENERATION_MODE=decode` or `replay` to select a path. Replay masks left padding
from attention, preserving prompt semantics for fitting requests.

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
