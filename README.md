# baremetalchat

An LLM training and inference runtime written in **x86-64 assembly and PTX**.
NASM code drives hand-written GPU kernels through the NVIDIA driver. Forward,
backward, AdamW/Muon updates, token-shard loading, loss, checkpoints and
autoregressive token selection run in the native executable.

The current objective is a usable, verifiable native training-to-inference
workflow. [The objective](docs/OBJECTIVE.md) defines its acceptance criteria.

## Supported native models

| Profile | Layers | Width | Heads × head width | Context | Parameters |
|---|---:|---:|---:|---:|---:|
| `native_byte_small` | 4 | 128 | 2 × 64 | 32 | 917,586 |
| `native_byte_medium` | 6 | 192 | 3 × 64 | 64 | 2,900,114 |
| `native_byte_custom` | 8 | 256 | 4 × 64 | 128 | 6,684,906 |

The first two are built-in defaults. The custom row uses the explicit geometry
configuration shown in [the native workflow](docs/native_linux.md).

These models use RMSNorm, rotary/QK normalization, causal/windowed attention, ReLU²,
value embeddings, learned residual scalars, an untied head and Muon/AdamW.
They have 256-token vocabularies. Byte tokenization preserves raw UTF-8 bytes
exactly. A short demonstration run establishes the mechanics; useful text
generation needs suitable data and training. All three geometries have GPU
workflow checks; the compiler's other geometry limits have CPU checks.

## Requirements

- Linux x86-64, Bash, NASM, GNU binutils/coreutils and `flock`.
- NVIDIA GPU/driver exposing `libcuda.so.1`; PTX kernels target `sm_80+`.
- `strace` for the full workflow verification command.

Python 3 and NumPy are optional tools for independent numerical checks.

No PyTorch, CUDA C/C++ compiler, BLAS library or model API is required. The
supported platform is native Linux.

## Train and generate

Run from the repository root. Preparation builds each model once for three
native steps. Preparation, tokenization, training, promotion and generation
invoke no Python and need no virtual environment.

```bash
mkdir -p build/native_demo
bash build/build_native_byte_tokens.sh
./build/byte_tokens encode examples/nanochat_local_train.txt build/native_demo/corpus_i32.bin
printf 'bar' > build/native_demo/prompt.txt
demo_suffix="demo_$(date +%s)_$$"

for demo_profile in native_byte_small native_byte_medium; do
  # The step count is compiled into the ELF.
  bash build/build_native_train.sh "$demo_profile" 3
  D24_DATALOADER_RESET=1 bash build/run_native_train.sh "$demo_profile" \
    build/native_demo/corpus_i32.bin
  bash build/promote_native_checkpoint.sh "$demo_profile" "$demo_suffix" 3
  bash build/run_native_generate.sh "$demo_profile" \
    build/native_demo/prompt.txt 4 "$demo_suffix"
done
```

Set `NASM=/absolute/path/to/nasm` if needed. Generation writes raw bytes to
stdout; redirect them to preserve arbitrary byte values. Incremental KV decode
is selected when the request fits its cache; longer requests use native replay.
See [the native Linux workflow](docs/native_linux.md) for split shards, changing
corpora, sampling, checkpoint selection and the exact Python boundary.

## Checkpoints and repeated runs

Parameters and optimizer moments persist across all steps **within one native
invocation**. A later invocation starts its optimizer schedule and moments again;
the saved dataloader cursor alone is not a training-resume checkpoint. Exact
cross-process optimizer/schedule resume is outside the supported native launcher.
Use the documented fresh-run procedure when changing corpora or training again.

Promotion creates a named inference snapshot with frozen value-embedding tables.
Promote before another profile overwrites the shared optimizer output paths.
Existing snapshot names are protected against accidental replacement.

## Verification

Run the native real-GPU workflow without Python or a virtual environment:

```bash
NATIVE_WORKFLOW_PYTHON_ORACLE=0 bash build/verify_native_workflow.sh
```

For independent numerical checks, create an optional NumPy environment:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
bash build/verify_native_workflow.sh
bash build/verify_native_backward.sh native_byte_small
bash build/verify_native_backward.sh native_byte_medium
NATIVE_MODEL_DEPTH=8 NATIVE_MODEL_DIM=256 NATIVE_CONTEXT_ROWS=128 \
  bash build/verify_native_backward.sh native_byte_custom
```

The workflow command builds an isolated working copy and exercises all three geometries
with real split shards, three optimizer steps, cursor wrap, checkpoint receipts,
native promotion and four generated tokens. It hides `.venv` throughout all three
models' preparation and execution, and rejects Python in their process traces.
It also checks decode/replay agreement. The optional post-run NumPy oracle
recomputes inference logits and inspects full checkpoint state, including
token-indexed embedding moments. Reports are retained; successful exit is the
acceptance result.

The complete workflow gate passed on native Linux with an RTX 4080 on 2026-11-11
(native compiler/frontend revision `589fc9c`). Both sizes prepared their models,
completed three real steps, promoted checkpoints and generated four tokens
through decode/replay with no Python preparation/runtime execution. Maximum
independent inference-logit errors were `1.64e-7` (small) and `7.15e-7` (medium).
The additional 8-layer custom run passed the same native workflow and independent
inference checks, with maximum logit error `1.79e-6`.
The independent float64 backward gates also passed: 96 finite-difference probes
across 32 used parameter tensors for small, 138 across 46 for medium, and 180
across 60 for custom, with a 0.2% relative tolerance. Each tensor has two directional probes and one sampled
coordinate; this does not check every scalar derivative. These gates cover F32.

A separate 64-step small-model run reduced loss from `5.535273` to `3.790226`
on a tiny repeated-text corpus, then promoted and generated 16 tokens natively.
This demonstrates fitting that corpus; it is not a text-quality result.

Run CPU component checks with:

```bash
bash tests/test_native_byte_tokens.sh
bash build/build_test_benchmark_schedule.sh
bash build/build_test_token_shards.sh
bash tests/test_native_train.sh
bash tests/test_native_generate.sh
./.venv/bin/python -m unittest discover -s tests -p 'test_native_*.py'
```

Independent GPU primitive checks remain available, including:

```bash
bash build/build_test_all_ptx.sh
bash build/build_test_training_primitives.sh
bash build/build_test_kv_cache_decode.sh
```

## Code map and Python boundary

```
asm/       Syscalls, CUDA driver bridge and native data/embedding utilities
ptx/       Hand-written GPU kernels
tests/     Assembly runtimes, subsystem tests and independent references
build/     Native preparation, launchers and verification commands
tools/     Native compilers/utilities and independent reference tooling
docs/      Objective, native workflow, data formats and coding conventions
```

`build/native_schedule` compiles immutable plans, optimizer schedules and float
assets using CPU x86-64 assembly. `build_native_runtime.sh`,
`build_native_adamw.sh` and `build_native_muon.sh` build the model's three
assembly components without running them. Generic model dimensions and their
limits are described in [the native workflow](docs/native_linux.md).

Native utilities handle byte tokenization, manifest writing, parameter
initialization and plan inspection. Python fixture generators,
`reference_schedule.py`, `reference_native_generation.py` and checkers support
independent validation; production commands do not invoke them.
The all-PTX test harness is maintained directly in `tests/test_all_ptx.asm`.
Training, corpus changes, promotion and generation use the native shell
entrypoints shown above.
