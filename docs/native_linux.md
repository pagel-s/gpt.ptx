# Native Linux workflow

Run commands from the repository root. Linux x86-64, an NVIDIA `sm_80+`
driver/GPU, Bash, NASM, GNU binutils/coreutils and `flock` are required. The driver
must expose `libcuda.so.1` to both linker and runtime. CUDA Toolkit compilers are
not required. Check the native driver bridge with:

```bash
mkdir -p build
bash build/build_test_cuda_bridge.sh
```

If NASM is outside `PATH`, export its directory in `PATH` for older component
scripts, or set `NASM=/absolute/path/to/nasm` for the native helpers.

## Offline preparation

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
bash build/build_native_byte_tokens.sh
bash build/build_native_train.sh native_byte_small 3
bash build/build_native_train.sh native_byte_medium 3
```

Preparation uses Python to emit schedule/topology and microbatch assets. Native
tools inspect the plans and initialize the complete parameter image. The ELF
contains a fixed outer-step count; rebuild to change it. Its `.meta` file records
the actual dimensions and processed token count. Runtime manifests can
subsequently change without Python.

| Profile | Layers | Width | Head width | Context rows | Vocabulary |
|---|---:|---:|---:|---:|---:|
| `native_byte_small` | 4 | 128 | 64 | 32 | 256 bytes |
| `native_byte_medium` | 6 | 192 | 64 | 64 | 256 bytes |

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

The corpus needs at least one context window. Byte IDs preserve arbitrary input
bytes, including UTF-8 encodings. The supported native models are the two byte
profiles above; older model/tokenizer profiles remain diagnostic paths. IDs are
validated and never folded into range.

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

The real-GPU verification command is `bash build/verify_native_workflow.sh`.
It builds both sizes in an isolated working copy, traces runtime `execve` calls
and runs an independent NumPy forward oracle after execution. Set
`NATIVE_WORKFLOW_PYTHON_ORACLE=0` to omit the post-run oracle. Production training,
promotion and generation invoke no Python in either case.

## Recorded workflow verification

The full command passed on native Linux/RTX 4080 on 2026-11-11, runtime revision
`025d589`. The retained run directory was
`/tmp/baremetalchat-native-verify.IPh98V/report`.

| Model | Parameters | Actual tokens/step | Real steps | Max independent logit error |
|---|---:|---:|---:|---:|
| small | 917,586 | 32 | 3 | `1.63913e-7` |
| medium | 2,900,114 | 64 | 3 | `7.15256e-7` |

The run checked full checkpoint finiteness and exact extents, token-indexed
WTE/value-embedding moments, cursor wrap, completion receipts, native promotion,
decode/replay agreement, preserved training state during generation and runtime
execution traces without Python. Whole-network derivative verification remains
a separate check; a three-step run is not a convergence result.
