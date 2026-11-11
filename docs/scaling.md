# Training scaling

Final source `2a41b13`, measured on 2026-11-11 on an RTX 4080 (16 GB),
i9-13900K and Linux. The model, gradients, optimizer state and arithmetic are
F32, with TF32 disabled. PyTorch is 2.11.0+cu128 with Triton 3.6.0.

All optimizer workers stopped before these runs. Builds, validation, compilation
and timing share one exclusive resource lock. Every implementation uses CPUs
0–15. There is one CUDA compute workload at a time, and PyTorch exits before
assembly/PTX timing begins. Each point retains three repetitions of ten warmup
updates followed by thirty measured updates: ninety samples, with medians and
interquartile ranges in the plots.

## Model size

Context is 128 byte tokens, device batch one and accumulation one. The five
models use identical initial weights, corpus windows and optimizer schedules
within each comparison. The input is a repeated 128-byte sequence.

![Current model-size comparison](training-comparison.svg)

| Layers × width | Parameters | Assembly/PTX ms/update | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 2.52 | 12.74 | 4.91 |
| 6 × 192 | 2.90M | 4.61 | 18.00 | 6.97 |
| 8 × 256 | 6.68M | 8.05 | 23.99 | 10.79 |
| 12 × 384 | 22.02M | 22.41 | 36.94 | 21.87 |
| 16 × 512 | 51.64M | 42.67 | 67.17 | 46.76 |

Assembly/PTX is 1.10–1.95× faster than compiled PyTorch on four model sizes.
Compiled PyTorch is about 2.5% faster at 22.02M parameters. These are complete
optimizer-update timings, including both Muon and AdamW.

[Raw measurements](training-comparison.json) and [CSV](training-comparison.csv)
retain every sample and numerical-check summary. Two PyTorch compiler processes
crashed before timing; fresh processes using the retained cache completed the
original full-graph configurations and numerical gates. The raw metadata records
both retries. All successful timing repetitions are included.

## Sequence length

The 8-layer, width-256 model uses one independent context per update. Sequence
lengths are 32, 64, 128, 256, 512, 1,024 and 2,048 byte tokens. A fixed-seed
131,071-token corpus supplies identical windows to each implementation.

![Sequence-length comparison](training-sequence.svg)

Assembly/PTX has lower median update latency through 512 tokens in this sweep.
Compiled PyTorch is faster at 1,024 and 2,048 tokens. Throughput is the number
of contributing tokens divided by completed update time.

## Effective batch

Effective batch `N = Bdev × A` counts independent length-`S` sequences per
optimizer update; the update consumes `N × S` tokens. `Bdev` is device batch
size and `A` is gradient accumulation. Both implementations average the token
loss across these independent sequences, with separate causal boundaries.

Assembly/PTX uses `Bdev=1, A=N`. PyTorch uses a simultaneous device batch
`Bdev=N, A=1`; its reference vectorizes the existing model over independent
sequences with `torch.vmap`, then averages their losses. Compiled measurements
use `torch.compile(fullgraph=True)` for the model and optimizer update.
This compares the implementations available on the final source at an equal
effective batch and token count.

![Effective-batch comparison](training-batch.svg)

Contexts 128 and 512 are measured at effective batches 1, 2, 4 and 8. Simultaneous
device batches remain an opportunity for assembly/PTX performance work; the
current implementation processes contributing contexts sequentially and retains
gradient means on the GPU.

[Scaling raw samples](training-scaling.json), [CSV](training-scaling.csv) and
[per-tensor numerical gates](training-scaling-validation.json) record all thirteen
geometries. The raw metadata includes source, corpus and reference hashes,
device batch, accumulation, effective batch, token count and CPU affinity.

## Timing and numerical checks

Samples cover forward, cross-entropy, backward, gradient handling and both
optimizer updates, with GPU completion accounted for. Data preparation, asset
generation, assembly/linking, CUDA initialization, compilation, warmup and final
checkpoint writing are excluded. Assembly/PTX keeps ordinary per-step input
reads, transfers and schedule handling; PyTorch preuploads input, target and
schedule views. See the [original methodology](benchmark.md#timing-boundaries)
for the completed `STEP_NS` timing boundary.

Every geometry passes a fresh one-update loss and full-gradient comparison
before timing. Optimizer validation then consumes the recovered native gradients
in the independent reference and checks every parameter, first moment and second
moment. Gradient tolerance is `rtol=0.005, atol=4e-7`; optimizer-state tolerance
is `rtol=0.005, atol=3e-6`. Scaling mean-loss tolerance is `2e-5`. Every selected
eager and compiled reference passes these gates with unchanged tolerances.

The combined source also passes 32 CPU tests, three production workflows at
accumulation eight, and fully independent three-update checks at
`4/128/S37/A3`, `8/256/S512/A2` and `16/512/S1024/A1`.
[Validation records](training-validation.json) retain complete per-tensor results.
The [history](performance-history.md) records known numerical limits in longer
independent F32 trajectories and at accumulation 64, together with the original
failed checks and isolated optimizer comparisons.

## Reproduction

The repository's model-size sweep accepts sequence length and measurement
counts. Run it from a clean source checkout with the benchmark environment from
the [setup instructions](benchmark.md#reproduce):

```bash
flock -x /tmp/baremetalchat-benchmark.lock taskset -c 0-15 env \
  BENCHMARK_PYTHON=/absolute/path/to/benchmark-env/bin/python \
  D24_GRAD_ACCUM_STEPS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
  BENCHMARK_CONTEXT=128 BENCHMARK_WARMUP=10 \
  BENCHMARK_STEPS=30 BENCHMARK_REPEATS=3 \
  bash build/benchmark.sh
```

For another sequence length, change `BENCHMARK_CONTEXT`. The effective-batch
reference is an external validation harness whose SHA-256 is retained in the
scaling metadata. It archives the source, builds each `S/A` geometry, checks a
one-update checkpoint, records completed assembly/PTX updates, then runs the
independently vectorized eager/compiled references. The full per-update samples
and per-tensor gate results are retained in the linked records.

The [original comparison](training-performance.svg) and its raw data remain
unchanged. The [milestone plot](training-progress.svg) preserves each recorded
optimization stage, including the final twenty-four-agent source.
