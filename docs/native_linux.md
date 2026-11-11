# Native Linux workflow

Run commands from the repository root. Linux x86-64, an NVIDIA `sm_80+`
driver/GPU, Bash, NASM, GNU binutils/coreutils and `flock` are required. The driver
must expose `libcuda.so.1` to both linker and runtime. CUDA Toolkit compilers are
not required. Check the native driver bridge with:

```bash
mkdir -p build
bash build/build_test_cuda_bridge.sh
```

If NASM is outside `PATH`, export its directory in `PATH` for component tests,
or set `NASM=/absolute/path/to/nasm` for the native helpers.

## Native preparation

```bash
bash build/build_native_byte_tokens.sh
bash build/build_native_train.sh native_byte_small 3
bash build/build_native_train.sh native_byte_medium 3
```

Preparation builds and invokes `build/native_schedule`, a syscall-only CPU
assembly compiler that emits model plans, complete optimizer schedules and float
assets. Native tools inspect the plans and initialize the complete parameter
image. No Python or virtual environment is used. The build-only helpers
`build_native_runtime.sh`, `build_native_adamw.sh` and `build_native_muon.sh` assemble its components; they
do not run training. The ELF contains a fixed outer-step count; rebuild to change
it. Its `.meta` file records actual dimensions and processed token count.
Runtime manifests and corpora can subsequently change without Python. Training
requires real int32 shards supplied through `run_native_train.sh`.

| Profile | Layers | Width | Head width | Context rows | Vocabulary |
|---|---:|---:|---:|---:|---:|
| `native_byte_small` | 4 | 128 | 64 | 32 | 256 bytes |
| `native_byte_medium` | 6 | 192 | 64 | 64 | 256 bytes |

The native compiler also accepts custom byte-model geometry. Set all three
variables together; an incomplete configuration is rejected:

```bash
NATIVE_MODEL_DEPTH=8 NATIVE_MODEL_DIM=256 NATIVE_CONTEXT_ROWS=128 \
  bash build/build_native_train.sh native_byte_custom 3
```

Depth must be even and within `4..32`, width a multiple of 64 within `64..1024`,
and context within `1..2048`. The head width is 64 and vocabulary 256; the
schedule is limited to two million iterations. Custom geometry has CPU
plan/asset checks. The example above also passed the complete GPU workflow:
8 layers, width 256, context 128 and 6,684,906 parameters. Other compiler limits
have CPU coverage; maximum-size GPU execution has not been established.

## Real data, both sizes

Encode the included text once using the syscall-only byte tool, then split it
into two nonempty int32 shards. Reads cross boundaries and wrap around their
concatenation. The example rebuilds each model to select its initial parameters.

```bash
mkdir -p build/native_demo
./build/byte_tokens encode examples/nanochat_local_train.txt build/native_demo/all_i32.bin
dd if=build/native_demo/all_i32.bin of=build/native_demo/a_i32.bin bs=4 count=100 status=none
dd if=build/native_demo/all_i32.bin of=build/native_demo/b_i32.bin bs=4 skip=100 status=none
printf 'bar' > build/native_demo/prompt.txt
demo_suffix="demo_$(date +%s)_$$"

for demo_profile in native_byte_small native_byte_medium; do
  bash build/build_native_train.sh "$demo_profile" 3
  D24_DATALOADER_RESET=1 bash build/run_native_train.sh "$demo_profile" \
    build/native_demo/a_i32.bin build/native_demo/b_i32.bin
  bash build/promote_native_checkpoint.sh "$demo_profile" "$demo_suffix" 3
  bash build/run_native_generate.sh "$demo_profile" \
    build/native_demo/prompt.txt 4 "$demo_suffix" >"build/native_demo/${demo_profile}_generated.bin"
done
```

Each shard must contain complete int32 tokens and be nonempty; reads wrap when
the combined stream is shorter than a context window. Byte IDs preserve arbitrary
input bytes, including UTF-8 encodings. The supported native models are the two
byte profiles above. IDs are validated and never folded into range.

Training prints one `KLOOP_STEP_CE_x1e6` line per optimizer step. Final shared
optimizer images and the `BMCNAT01` model/step receipt are written under
`tests/benchmark_schedule/`. Promote before training a different profile, because
those optimizer output names are shared. Promotion freezes value tables and
refuses an existing suffix. Generation selects a snapshot for its invocation and
restores the previous loader, cursor and manifests.

## A different corpus without Python or rebuilding

Encode the corpus, then select the prepared initial model for a fresh run. For
the small profile, the initial model has depth 4:

```bash
mkdir -p build/native_demo
./build/byte_tokens encode /absolute/path/new_corpus.txt build/native_demo/new_i32.bin
demo_base=tests/benchmark_schedule/native_byte_small
./build/native_manifest runtime "${demo_base}_runtime_manifest.bin" 4 \
  '' '' '' '' '' '' '' \
  "${demo_base}_native_initial_parameters_f32.bin" \
  "${demo_base}_value_embed_lookup_initial_i64.bin"
D24_DATALOADER_RESET=1 bash build/run_native_train.sh native_byte_small \
  build/native_demo/new_i32.bin
```

For `native_byte_medium`, use its prefix and depth `6`. The compiled step count
is unchanged. Do not rewrite active manifests during a run; the run/promotion
wrappers serialize access with `.native_runtime.lock`.

`D24_DATALOADER_STRIDE` defaults to the actual tokens processed per optimizer
step, and `D24_DATALOADER_INIT_CURSOR` defaults to zero. A saved cursor takes
precedence unless `D24_DATALOADER_RESET=1` is explicit. Changed shard paths or
configuration require that reset when a saved cursor exists. Keep corpus files
unchanged while using their saved cursor.

## Repeated runs and recovery

K steps share parameters, AdamW moments and Muon state in memory. Launching again
initializes a new optimizer run and restarts its schedule. Preserving the data
cursor does **not** restore optimizer history or a global step. Exact
process-to-process training resume is not supported by this interface. Named
promotions are inference snapshots, not training-resume commands.

The cursor is atomically published after both final optimizer checkpoints close.
Checkpoint files themselves are not transactional. A failed run's output files
must not be treated as a valid checkpoint merely because they exist; promotion
requires a matching completion receipt and model-specific file extents.

## Generation and verification

Generation writes raw bytes to stdout. Default selection is greedy. Sampling
also runs inside the native executable:

```bash
NATIVE_GENERATION_SAMPLE=1 NATIVE_GENERATION_TOP_K=5 \
  NATIVE_GENERATION_TEMPERATURE_MILLI=800 NATIVE_GENERATION_SEED=42 \
  bash build/run_native_generate.sh native_byte_small build/native_demo/prompt.txt 4 "$demo_suffix"
```

Automatic mode uses incremental KV decode when prompt plus requested output fits
the cache; otherwise native replay slides the context. Set
`NATIVE_GENERATION_MODE=decode` or `replay` to require a path. Replay excludes left
padding from attention, giving fitting requests the same prompt semantics.

Run the real-GPU workflow without Python or a virtual environment:

```bash
NATIVE_WORKFLOW_PYTHON_ORACLE=0 bash build/verify_native_workflow.sh
```

It builds all three geometries (small, medium and custom 8/256/128) in an isolated
working copy and traces preparation,
tokenization, training, promotion and generation. Any Python execution is
rejected, and `.venv` remains absent throughout all three models' native stages.
The default setting also runs an independent NumPy oracle after all those
stages finish. To enable that check, prepare an optional environment first:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
bash build/verify_native_workflow.sh
```

Only the post-run oracle receives a `.venv` symlink. Preparation and production
execution use no Python with either setting.

## Recorded workflow verification

The complete workflow gate passed on native Linux/RTX 4080 on 2026-11-11, native
compiler/frontend revision `589fc9c`. The retained run directory was
`/tmp/baremetalchat-native-verify.Bbkfl9/report`.

| Model | Parameters | Actual tokens/step | Real steps | Max independent logit error |
|---|---:|---:|---:|---:|
| small | 917,586 | 32 | 3 | `1.63913e-7` |
| medium | 2,900,114 | 64 | 3 | `7.15256e-7` |
| custom (8 layers, width 256) | 6,684,906 | 128 | 3 | `1.78814e-6` |

The run checked full checkpoint finiteness and exact extents, token-indexed
WTE/value-embedding moments, cursor wrap, completion receipts, native promotion,
decode/replay agreement and preserved training state during generation. Both
models' preparation and runtime traces contained no Python execution; `.venv`
remained absent until the independent post-run oracles. Whole-network derivative verification remains
a separate check below; a three-step run is not a convergence result.

The custom geometry was checked in a separate native Linux/RTX 4080 run retained
at `/tmp/baremetalchat-native-verify.qatKmu/report`. Native preparation, K=3
training, promotion and both generation engines passed with no Python execution
or visible `.venv`; the independent oracle ran afterward. Decode/replay maximum
logit difference was `3e-7`. The table's custom error is against that independent
inference reference.

A separate small-model run completed 64 steps on four repetitions of
`baremetal chat.\n`. Mean training CE fell from `5.535273` to `3.790226` (31.53%).
The run checked finite checkpoint images, cursor/receipt step 64, native
promotion and 16-token generation with no Python runtime execution. Decode and
replay produced identical IDs; maximum logit differences were `2.38e-7` between
engines and `7.15e-7` against the independent reference. Artifacts were retained
at `/tmp/baremetalchat-longrun.wyL2ir/report`. This demonstrates fitting a tiny
corpus; it does not establish language quality.

## Independent backward verification

Run each profile's isolated fresh one-step test:

```bash
bash build/verify_native_backward.sh native_byte_small
bash build/verify_native_backward.sh native_byte_medium
NATIVE_MODEL_DEPTH=8 NATIVE_MODEL_DIM=256 NATIVE_CONTEXT_ROWS=128 \
  bash build/verify_native_backward.sh native_byte_custom
```

The native process trains with repeated token IDs above the context-row range.
After it exits, a separate float64 NumPy model recomputes mean causal CE and
central finite differences. The checker recovers raw gradients from the fresh
AdamW/Muon first moments, then compares two full-array directions and one
sampled coordinate for every used tensor. It also rejects gradients on absent
embedding IDs and unused parameters. The default relative tolerance is 0.2%,
with a `2e-9` absolute term and separate sign/convergence checks. It does not
check every scalar derivative or prove the full BF16 path.

All three F32 gates passed on native Linux/RTX 4080 on 2026-11-11:

| Model | Used tensors | Finite-difference probes | Native CE | Float64 CE | Worst relative gradient error |
|---|---:|---:|---:|---:|---:|
| small | 32 | 96 | `5.562215805` | `5.562216170` | `0.0131%` |
| medium | 46 | 138 | `5.608165741` | `5.608165792` | `0.0224%` |
| custom (8 layers, width 256) | 60 | 180 | `5.678632259` | `5.678632508` | `0.0202%` |

The retained JSON reports are
`/tmp/baremetalchat-native-backward.supBvj/report/backward.json`,
`/tmp/baremetalchat-native-backward.hpmZ9x/report/backward.json` and
`/tmp/baremetalchat-native-backward.GGv8uM/report/backward.json`.
