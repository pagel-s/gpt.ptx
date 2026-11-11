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

Both use RMSNorm, rotary/QK normalization, causal/windowed attention, ReLU²,
value embeddings, learned residual scalars, an untied head and Muon/AdamW.
Both have 256-token vocabularies. Byte tokenization preserves raw UTF-8 bytes
exactly. A short demonstration run establishes the mechanics; useful text
generation needs suitable data and training. These are the supported native
profiles.

## Requirements

- Linux x86-64, Bash, NASM, GNU binutils/coreutils and `flock`.
- NVIDIA GPU/driver exposing `libcuda.so.1`; PTX kernels target `sm_80+`.
- Python 3 and NumPy in `.venv/` for **offline preparation** and optional checks.
- `strace` for the full workflow verification command.

No PyTorch, CUDA C/C++ compiler, BLAS library or model API is required. The
supported platform is native Linux.

## Train and generate

Run from the repository root. Preparation builds each model once for three
native steps. Training, promotion and generation then invoke no Python.

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
mkdir -p build/native_demo
bash build/build_native_byte_tokens.sh
./build/byte_tokens encode examples/nanochat_local_train.txt build/native_demo/corpus_i32.bin
printf 'bar' > build/native_demo/prompt.txt
demo_suffix="demo_$(date +%s)_$$"

for demo_profile in native_byte_small native_byte_medium; do
  # Offline preparation uses Python; the step count is compiled into the ELF.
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

Run the real-GPU workflow and independent backward checks with:

```bash
bash build/verify_native_workflow.sh
bash build/verify_native_backward.sh native_byte_small
bash build/verify_native_backward.sh native_byte_medium
```

The workflow command builds an isolated working copy and exercises both sizes
with real split shards, three optimizer steps, cursor wrap, checkpoint receipts,
native promotion and four generated tokens. It checks decode/replay agreement and traces process
execution to reject Python in runtime stages. The optional post-run NumPy oracle
recomputes inference logits and inspects full checkpoint state, including
token-indexed embedding moments. Reports are retained; successful exit is the
acceptance result.

The full workflow gate passed on native Linux with an RTX 4080 on 2026-11-11
(runtime revision `03f1032`). Both sizes completed three real steps, checkpoint
promotion and four-token decode/replay with no Python runtime execution. Maximum
independent inference-logit errors were `1.64e-7` (small) and `7.15e-7` (medium).
The independent float64 backward gates also passed: 96 finite-difference probes
across 32 used parameter tensors for small, and 138 across 46 for medium, with a
0.2% relative tolerance. Each tensor has two directional probes and one sampled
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
build/     Offline preparation, native launchers and verification commands
tools/     Native manifest/plan utilities, offline generators and checkers
docs/      Objective, native workflow, data formats and coding conventions
```

`tools/gen_benchmark_schedule.py` is the only Python generator used to prepare
the production model. It emits immutable plans and initial assets before the
native loop runs. `build_native_runtime.sh`, `build_native_adamw.sh` and
`build_native_muon.sh` build its three assembly components without running them.

Native utilities handle byte tokenization, manifest writing, parameter
initialization and plan inspection. The remaining Python fixture generators,
checkers and `reference_native_generation.py` support independent validation.
The all-PTX test harness is maintained directly in `tests/test_all_ptx.asm`.
Training, corpus changes, promotion and generation use the native shell
entrypoints shown above.
