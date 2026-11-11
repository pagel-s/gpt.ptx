# Training scaling

Source `7eb16b2f1965e0c465800dcf8e2a04e90569799b`, measured on 2026-11-11 on an
RTX 4080 (16 GB), i9-13900K and Linux. Training arithmetic, gradients and optimizer
state are F32; TF32 is disabled. PyTorch is 2.11.0+cu128 with Triton 3.6.0.

Each measured source is frozen before timing. Builds, validation, compilation and
measurements share `/tmp/bmc-opt-gpu.lock`. Both implementations use CPUs 0–15;
native and reference processes run sequentially after optimization workers stop.
Each training point retains three repetitions of ten warmup and thirty measured
updates: ninety samples, with medians and interquartile ranges in the plots.

## Model size

Context is 128 byte tokens, device batch one and accumulation one. Each comparison
uses matching initial weights, repeated 128-byte corpus windows and schedules.

![Current model-size comparison](training-comparison.svg)

| Layers × width | Parameters | Assembly/PTX ms/update | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 1.91 | 12.06 | 4.57 |
| 6 × 192 | 2.90M | 3.69 | 18.49 | 6.68 |
| 8 × 256 | 6.68M | 7.10 | 23.55 | 10.14 |
| 12 × 384 | 22.02M | 19.00 | 35.66 | 20.73 |
| 16 × 512 | 51.64M | 36.61 | 65.52 | 45.32 |

Assembly/PTX has lower medians on all five sizes, providing
1.09–2.39× compiled PyTorch's throughput. Both Muon and AdamW are included.
[Raw measurements](training-comparison.json) and [CSV](training-comparison.csv)
retain every sample and numerical summary. Compiler caches were reused; every
full-graph numerical gate was rerun.

Short-model timings are multimodal. Earlier identical-source/binary A/A controls
produced an apparent 6% difference at 6 layers, width 192; a 100-update warmup did
not consistently remove it. All repetitions and cold controls remain retained.
Small changes between separate historical sweeps provide limited evidence of a
code speedup; the paired comparisons below use alternating runs.

## Sequence length

The 8-layer, width-256 model uses one independent context per update. A fixed-seed
131,071-token corpus supplies matching windows to both implementations.

![Sequence-length comparison](training-sequence.svg)

| Sequence tokens | Assembly/PTX ms/update | PyTorch compiled ms/update |
|---|---:|---:|
| 32 | 6.29 | 10.05 |
| 64 | 6.42 | 10.43 |
| 128 | 7.13 | 10.32 |
| 256 | 7.50 | 10.36 |
| 512 | 8.26 | 10.59 |
| 1,024 | 10.26 | 13.49 |
| 2,048 | 16.38 | 23.52 |

Assembly/PTX has lower median latency at all seven measured batch-one lengths.
The dashed curve retains the device-batching baseline. [Scaling
history](training-scaling-progress.json) preserves all five complete sweeps,
including references, raw samples and source metadata.

## Effective batch

Effective batch `N = Bdev × A` counts independent length-`S` sequences per update;
each update consumes `N × S` tokens. `Bdev` is simultaneous device batch size and
`A` is gradient accumulation. Independent causal boundaries and the mean token
loss are preserved.

Both implementations use `Bdev=N, A=1`. PyTorch vectorizes the existing model
with `torch.vmap` and averages the sequence losses; compiled measurements use
`torch.compile(fullgraph=True)` for the model and optimizer update.

![Effective-batch comparison](training-batch.svg)

| Context | Device batch | Assembly/PTX ms/update | PyTorch compiled ms/update | Lower median |
|---|---:|---:|---:|---|
| 128 | 2 | 7.38 | 10.10 | Assembly/PTX |
| 128 | 4 | 8.08 | 10.09 | Assembly/PTX |
| 128 | 8 | 9.42 | 10.70 | Assembly/PTX |
| 512 | 2 | 9.69 | 11.82 | Assembly/PTX |
| 512 | 4 | 12.80 | 14.17 | Assembly/PTX |
| 512 | 8 | 20.19 | 20.92 | Assembly/PTX |
| 1,024 | 2 | 14.15 | 17.03 | Assembly/PTX |
| 1,024 | 4 | 22.92 | 26.49 | Assembly/PTX |
| 1,024 | 8 | 48.11 | 51.91 | Assembly/PTX |

Assembly/PTX has lower medians in all nine settings. Differences
close to the interquartile ranges should be read with the documented variability.
A separate wider model, **4 layers × width 512, context 1,024, device batch 8**,
takes 73.71 ms versus compiled PyTorch's 58.26 ms;
it is retained in the raw records and kept separate from the width-256 curves.

The historical accumulation curve uses `Bdev=1,A=N`; the device-batch baseline
and current curve use `Bdev=N,A=1`. Accumulation took 20.35 ms at context
128/batch eight and 30.78 ms at context 512/batch eight. The `bee6122` feature
sweep measured 9.85 ms and 22.66 ms. Its separate same-source one-repeat check
measured 20.31→10.60 ms and 30.82→22.93 ms. All historical samples remain fixed.

[Scaling samples](training-scaling.json), [CSV](training-scaling.csv) and
[per-tensor gates](training-scaling-validation.json) cover seventeen geometries.
Metadata records full source, corpus/reference hashes, physical device batch,
accumulation, effective batch, contributing tokens and CPU affinity.

## Training timing and numerical checks

Samples cover forward, cross-entropy, backward, gradient handling and both
optimizer updates, with GPU completion accounted for. Data preparation, asset
generation, assembly/linking, CUDA initialization, compilation, warmup and final
checkpoint writes are excluded. Ordinary per-step input reads, transfers and
schedule handling remain within the assembly/PTX timing boundary. PyTorch
preuploads its input, target and schedule views. See the
[original methodology](benchmark.md#timing-boundaries).

Every published geometry passes a fresh loss and full-gradient check before
timing. Publication optimizer checks consume recovered native gradients and
check every parameter and moment. The separate fourteen positive whole-network
checks compute all gradients and optimizer steps independently from initial
weights. Original tolerances remain `rtol=0.005, atol=4e-7` for gradients,
`rtol=0.005, atol=3e-6` for optimizer state and `atol=2e-5` for mean loss. Every
eager and full-graph compiled point passes its complete gate.

The final source passes 34 CPU tests and three B3/A2/K3 production workflows,
including cursor wrap, exact checkpoint extents, promotion, decode/replay,
independent logits and execution traces. Fourteen independent training cases
cover all five core sizes, odd sequence lengths, B3/A2 accumulation, B8 at
contexts 128/512/1,024, B16 at context 513, B2 at context 2,048 and width 512 at
context 1,024/B8. Case-specific update counts and all tensor checks are retained
in [optimization validation](batch-optimization-validation.json).

Seven paired native comparisons against `bee6122` retain all four gradient and
optimizer images byte for byte after 41 updates, with ninety samples per revision
and case. Width-256 batch comparisons measure 1.04–1.16× throughput, the wider
4/512 case measures 1.12×, and the small odd-length case measures 1.004×.
All five optimization contexts finished their five-candidate budgets before the
final measurements. Seventeen selected commits change assembly/PTX sources.
A separate Bash promotion fix reads checkpoint-plan qwords consistently on
uutils coreutils; 28 parser checks and an actual 16/512 trained-checkpoint
promotion pass. All trained states and frozen assets remain unchanged.

One inherited strict **`8/256/S256/B8/A1/K3` failure** remains: four gradient
elements and nine parameter elements exceed the original tolerances. The final
source reproduces the failing parent `1ac32c4` byte for byte in all native gradient,
optimizer and loss records. Its one-update check passes. This failed three-update
gate is excluded from the fourteen positive checks; tolerances are unchanged.

The current reference sweep encountered a Torch Dynamo segmentation fault while
compiling context 64, before that point’s compiled timing. A fresh-process resume
completed all remaining gates and samples, preserving the twenty completed
measurement records byte for byte. PTXAS autotuning warnings and both worker
logs remain in the published manifest; the selected compiled kernels pass their
original numerical gates.

## Earlier validation

At the device-batch feature milestone, source `bee6122` passed 34 CPU tests, 77 attention component checks and
nine fully independent full-network comparisons. The independent reference
computes its own gradients and every optimizer step from the initial weights;
these checks use no recovered native gradients. Every parameter, gradient and
moment element passes the original tolerances; worst mean-loss error is
1.13e-6. Cases cover `4/64/S1/B3/A1/K3`, `4/128/S37/B3/A2/K3`,
`8/256/S128/B8/A1/K3`, `8/256/S512/B8/A1/K3`, `8/256/S2048/B2/A1/K1`,
`4/64/S1/B64/A1/K3`, `4/128/S129/B3/A1/K1`, `12/384/S128/B2/A1/K1`
and `16/512/S128/B2/A1/K1`. Three B3/A2/K3 production workflows pass cursor
wrap, checkpoints, promotion, decode/replay and independent inference logits.
[Batching validation](batching-validation.json) retains the reports.

At the preceding accumulation milestone, source `37387ef` passed 32 CPU tests and three A8/K3 production workflows
covering cursor wrap, checkpoints, promotion, decode/replay and independent
inference logits. Five independent K1 checks cover the published model sizes;
eight fully independent K3 trajectories cover `4/64/S1/A1`, `4/128/S37/A3`,
`6/192/S128/A1`, `12/384/S128/A1`, `8/256/S513/A2`, `8/256/S2048/A1`,
`8/256/S512/A8` and `16/512/S1024/A1`.

[Validation records](training-validation.json) retain all ten ledgers, selected
and rejected candidate evidence, 233 raw reports, final numerical results and
three paired K41 comparisons. A separate source audit found an optional BF16 MMA
consumer reading beyond the sparse F32 output band. Explicit F32 dispatch guards
correct it; 32 dispatch combinations and actual poison-consumer controls pass.
Whole-model BF16 verification remains outside this scope.

The feature milestone’s PyTorch sweep initially encountered a Triton coalescing-pass compiler
failure at sequence length 256, before timing that compiled point. A fresh-process
resume completed every remaining numerical gate and timing point. All successful
samples and the failed compiler log are retained in the batching report.

Strict multi-step F32 failures remain recorded, including inherited cases at
`6/192/S65/A3/K3`, `4/128/S129/A3/K3` and `8/256/S1024/A1/K3` that reproduce
byte-identically on their immutable controls. Earlier large-model K41, A64 and
wide-head limits remain in the [history](performance-history.md),
[hardening report](hardening.md) and raw records. Held-out language quality and
long-run convergence are separate evaluation work.

## Native generation

Initial-weight inference compares immutable sources `bee6122` and `7eb16b2`, built
in separate archives with B1/A1, seed 42 and identical deterministic prompts.
Each case retains one warmup and five alternating measured runs per revision.
Warmups are excluded from the medians; private CUDA caches are retained afterward.

Timing covers the complete native executable: process startup, model loading,
CUDA/JIT initialization, prompt prefill, decode, greedy selection, output writes
and teardown. Build and manifest preparation, output checks and independent
references are outside timing. These measurements cover the native executable
launched by the generation wrapper.

| Layers × width | Context | Prompt bytes | New bytes | Baseline seconds | Current seconds | Throughput ratio |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 128 | 37 | 17 | 20 | 0.199 | 0.207 | 0.96× |
| 8 × 256 | 512 | 256 | 256 | 0.470 | 0.356 | 1.32× |
| 16 × 512 | 512 | 256 | 256 | 1.040 | 0.793 | 1.31× |
| 8 × 256 | 2,048 | 1,024 | 1,024 | 3.066 | 1.408 | 2.18× |

All tokens and logit bits match across both sources, warmups and measured runs.
The short request measures 0.96× and remains in the report. Separate short F32 and
generation-BF16 checks pass independent NumPy logits in subprocesses rooted in
each archived revision. These checks cover generation arithmetic; whole-model
BF16 training remains separate. Trained-checkpoint workflows are verified
separately from these initial-weight timings.

[Inference samples and provenance](inference-comparison.json) retain every timing,
output hash, source archive, binary/harness hash and exact timing boundary.

## Reproduction

From a clean checkout with the [benchmark environment](benchmark.md#reproduce):

```bash
flock -x /tmp/bmc-opt-gpu.lock taskset -c 0-15 env \
  BENCHMARK_PYTHON=/absolute/path/to/benchmark-env/bin/python \
  DEVICE_BATCH_SIZE=1 D24_GRAD_ACCUM_STEPS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
  BENCHMARK_CONTEXT=128 BENCHMARK_WARMUP=10 \
  BENCHMARK_STEPS=30 BENCHMARK_REPEATS=3 \
  bash build/benchmark.sh
```

Change `BENCHMARK_CONTEXT` for another sequence length. The effective-batch
reference is an external validation harness whose SHA-256 is retained in the
scaling metadata; its complete source is embedded in
[optimization validation](batch-optimization-validation.json) under
`validation_helpers`. The inference comparison harness is embedded there too.
The scaling harness archives the source, builds each geometry, checks its
one-update checkpoint, records completed updates, then runs the independent
eager and compiled vectorized references.

The original comparison and its raw data remain fixed. The
[milestone plot](training-progress.svg) retains every stage; scaling history
includes the twenty-four-, twenty-nine- and thirty-nine-context sweeps, the
simultaneous-batching implementation and this five-context optimization round.
