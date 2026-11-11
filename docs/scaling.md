# Training scaling

Model-size source `37387ef` and sequence/device-batch source `bee6122`, measured
on 2026-11-11 on an RTX 4080 (16 GB), i9-13900K and Linux.
Model arithmetic, gradients and optimizer state are F32;
TF32 is disabled. PyTorch is 2.11.0+cu128 with Triton 3.6.0.

Each measured source is frozen before timing. Builds, validation,
compilation and timing share one exclusive resource lock. Both implementations
use CPUs 0–15. PyTorch exits before assembly/PTX timing begins. Each point keeps
three repetitions of ten warmup updates and thirty measured updates: ninety
samples, with medians and interquartile ranges shown in the plots.

## Model size

Context is 128 byte tokens, device batch one and accumulation one. Each comparison
uses matching initial weights, corpus windows and optimizer schedules. The input
is a repeated 128-byte sequence.

![Current model-size comparison](training-comparison.svg)

| Layers × width | Parameters | Assembly/PTX ms/update | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 2.10 | 12.00 | 4.58 |
| 6 × 192 | 2.90M | 3.99 | 17.85 | 6.91 |
| 8 × 256 | 6.68M | 7.32 | 24.17 | 10.70 |
| 12 × 384 | 22.02M | 19.75 | 36.65 | 21.25 |
| 16 × 512 | 51.64M | 37.46 | 67.19 | 46.28 |

Assembly/PTX has lower median update latency on all five sizes, providing
1.08–2.19× compiled PyTorch's throughput. These measurements include both Muon
and AdamW. [Raw measurements](training-comparison.json) and
[CSV](training-comparison.csv) retain every sample and numerical summary.
Inductor/Triton caches were reused; every full-graph numerical gate was rerun.

Short-model timings are multimodal. Earlier identical-source/binary A/A controls
produced an apparent 6% difference at 6 layers, width 192; increasing warmup to
100 updates did not consistently remove it. All repetitions and cold controls
are retained. Tiny changes between historical points provide limited evidence
of a code speedup.

## Sequence length

The 8-layer, width-256 model uses one independent context per update. A fixed-seed
131,071-token corpus supplies matching windows to each implementation.

![Sequence-length comparison](training-sequence.svg)

| Sequence tokens | Assembly/PTX ms/update | PyTorch compiled ms/update |
|---|---:|---:|
| 32 | 6.50 | 10.79 |
| 64 | 6.73 | 10.62 |
| 128 | 7.11 | 10.32 |
| 256 | 7.53 | 10.22 |
| 512 | 8.57 | 10.72 |
| 1,024 | 10.66 | 13.69 |
| 2,048 | 17.48 | 24.22 |

Assembly/PTX has lower median latency at every measured batch-one length.
At 2,048 tokens it provides about 39% more throughput than compiled PyTorch.
The dashed curve retains the thirty-nine-context assembly/PTX sweep.
[Scaling history](training-scaling-progress.json) preserves all four complete
sweeps, including their references, raw samples and source metadata.

## Effective batch

Effective batch `N = Bdev × A` counts independent length-`S` sequences per update;
each update consumes `N × S` tokens. `Bdev` is simultaneous device batch size and
`A` is gradient accumulation. Separate causal boundaries and the mean token-loss
objective are preserved.

Both implementations use `Bdev=N, A=1`; the reference
vectorizes the existing model over independent sequences with `torch.vmap`, then
averages their losses. Compiled measurements use `torch.compile(fullgraph=True)`
for the model and optimizer update.

![Effective-batch comparison](training-batch.svg)

| Context | Effective batch | Assembly/PTX ms/update | PyTorch compiled ms/update | Lower median |
|---|---:|---:|---:|---|
| 128 | 2 | 7.61 | 10.56 | Assembly/PTX |
| 128 | 4 | 8.65 | 10.44 | Assembly/PTX |
| 128 | 8 | 9.85 | 11.11 | Assembly/PTX |
| 512 | 2 | 10.42 | 12.06 | Assembly/PTX |
| 512 | 4 | 14.06 | 14.37 | Assembly/PTX |
| 512 | 8 | 22.66 | 21.75 | PyTorch compiled |

Assembly/PTX has lower medians in five of these six settings. The 2.2% difference
at context 512/batch four is small relative to documented timing variability.
At context 512/batch eight, compiled PyTorch's update takes 21.75 ms versus
22.66 ms, a remaining 4.2% latency gap.

The dashed curve preserves the preceding accumulation implementation, which
took 20.35 ms at context 128/batch eight and 30.78 ms at context 512/batch eight.
A controlled one-repeat comparison of accumulation and simultaneous batching
on the same feature source gave 20.31→10.60 ms and 30.82→22.93 ms respectively;
the main figure uses the separate ninety-sample publication sweep above.

[Scaling samples](training-scaling.json), [CSV](training-scaling.csv) and
[per-tensor numerical gates](training-scaling-validation.json) cover thirteen
geometries. Metadata records source, corpus and reference hashes, physical device
batch, accumulation, effective batch, contributing tokens and CPU affinity.

## Timing and numerical checks

Samples cover forward, cross-entropy, backward, gradient handling and both
optimizer updates, with GPU completion accounted for. Data preparation, asset
generation, assembly/linking, CUDA initialization, compilation, warmup and final
checkpoint writes are excluded. Ordinary per-step input reads, transfers and
schedule handling remain within the assembly/PTX timing boundary. PyTorch
preuploads its input, target and schedule views. See the
[original methodology](benchmark.md#timing-boundaries).

Every geometry passes a fresh loss and full-gradient check before timing.
Optimizer verification consumes recovered native gradients in the independent
reference and checks every parameter and moment. Tolerances remain
`rtol=0.005, atol=4e-7` for gradients, `rtol=0.005, atol=3e-6` for optimizer state,
and `atol=2e-5` for scaling mean loss. Every eager and full-graph compiled point
passes its complete gate.

Batched source `bee6122` passes 34 CPU tests, 77 attention component checks and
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

The preceding source `37387ef` passes 32 CPU tests and three A8/K3 production workflows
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

The fresh PyTorch sweep initially encountered a Triton coalescing-pass compiler
failure at sequence length 256, before timing that compiled point. A fresh-process
resume completed every remaining numerical gate and timing point. All successful
samples and the failed compiler log are retained in the batching report.

Strict multi-step F32 failures remain recorded, including inherited cases at
`6/192/S65/A3/K3`, `4/128/S129/A3/K3` and `8/256/S1024/A1/K3` that reproduce
byte-identically on their immutable controls. Earlier large-model K41, A64 and
wide-head limits remain in the [history](performance-history.md),
[hardening report](hardening.md) and raw records. Held-out language quality and
long-run convergence are separate evaluation work.

## Reproduction

From a clean checkout with the [benchmark environment](benchmark.md#reproduce):

```bash
flock -x /tmp/baremetalchat-benchmark.lock taskset -c 0-15 env \
  BENCHMARK_PYTHON=/absolute/path/to/benchmark-env/bin/python \
  DEVICE_BATCH_SIZE=1 D24_GRAD_ACCUM_STEPS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
  BENCHMARK_CONTEXT=128 BENCHMARK_WARMUP=10 \
  BENCHMARK_STEPS=30 BENCHMARK_REPEATS=3 \
  bash build/benchmark.sh
```

Change `BENCHMARK_CONTEXT` for another sequence length. The effective-batch
reference is an external validation harness whose SHA-256 is retained in the
scaling metadata. It archives the source, builds each geometry, checks its
one-update checkpoint, records completed updates, then runs the independent
eager and compiled vectorized references.

The original comparison and its raw data remain fixed. The
[milestone plot](training-progress.svg) retains every stage; scaling history
includes the twenty-four-, twenty-nine- and thirty-nine-context sweeps and the
simultaneous-batching implementation.
