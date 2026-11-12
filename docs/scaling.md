# Training scaling

Source `3285b9052d0db86f0a3de656f44e80b7b9435277`, measured on 2026-11-11 on an RTX 4080 (16 GB), i9-13900K and Linux.
Training arithmetic, gradients and optimizer state are F32; TF32 is disabled.
Builds, validation, compilation and measurements share `/tmp/bmc-opt-gpu.lock`,
use CPUs 0–15 and run native/reference processes sequentially. Each training
point retains three repetitions of ten warmup and thirty measured updates.
Reference versions, all samples and source hashes remain in the raw metadata.
The 19 scaling geometries retain 56 valid timing records;
with 15 core records, the publication contains
71 records of ninety samples each.

## Model size

Context is 128 byte tokens, with device batch one and accumulation one. Models
use matching initial weights, repeated 128-byte corpus windows and schedules.

![Current model-size comparison](training-comparison.svg)

| Layers × width | Parameters | Assembly/PTX ms/update | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 2.10 | 12.04 | 4.96 |
| 6 × 192 | 2.90M | 3.75 | 17.82 | 6.75 |
| 8 × 256 | 6.68M | 7.10 | 23.20 | 9.96 |
| 12 × 384 | 22.02M | 19.05 | 35.69 | 20.78 |
| 16 × 512 | 51.64M | 36.61 | 65.39 | 45.24 |

Assembly/PTX has lower medians in 5 of 5 sizes, with
1.091–2.357× compiled PyTorch's throughput. Both Muon and AdamW are included.
[Raw measurements](training-comparison.json) and [CSV](training-comparison.csv)
retain every sample. Small models have documented timing variability: identical
source/binary A/A runs once differed by 6%, and longer warmup did not reliably
remove it. Small differences between historical sweeps have limited attribution.

## Larger models

[GPT-2-scale measurements](gpt2-scale.md) add 12/768 (86.51M parameters) and
30/576 (121.95M) at contexts 128 and 1,024 with batch one. Assembly/PTX measures
1.12–1.18× compiled PyTorch's throughput across these four settings. All eight
independent one- and three-update checks pass. The separate figure and raw
samples retain these additional settings alongside the existing core history.

## Sequence length

The 8-layer/width-256 model uses one context per update; a fixed-seed 131,071-token
corpus supplies matching windows to both implementations.

![Sequence-length comparison](training-sequence.svg)

| Sequence tokens | Assembly/PTX ms/update | PyTorch compiled ms/update |
|---|---:|---:|
| 32 | 6.30 | 10.06 |
| 64 | 6.40 | 9.98 |
| 128 | 7.10 | 10.06 |
| 256 | 7.47 | 10.39 |
| 512 | 8.29 | 10.56 |
| 1,024 | 10.20 | 13.44 |
| 2,048 | 16.21 | 23.46 |

Assembly/PTX has lower latency in 7 of 7 measured lengths.
[Scaling history](training-scaling-progress.json) preserves every earlier sweep,
including the first-five-context source `7eb16b2`.

## Effective batch

Effective batch is `N=Bdev×A`, with `N×S` contributing tokens per update.
Both current implementations use `Bdev=N,A=1`, independent causal boundaries
and the same mean token loss. PyTorch uses `torch.vmap` and
`torch.compile(fullgraph=True)` for the model and optimizer update.

![Effective-batch comparison](training-batch.svg)

| Context | Device batch | Assembly/PTX ms/update | PyTorch compiled ms/update | Lower median |
|---|---:|---:|---:|---:|
| 128 | 2 | 7.37 | 10.08 | Assembly/PTX |
| 128 | 4 | 8.06 | 10.03 | Assembly/PTX |
| 128 | 8 | 9.44 | 10.67 | Assembly/PTX |
| 512 | 2 | 9.60 | 11.80 | Assembly/PTX |
| 512 | 4 | 12.65 | 14.18 | Assembly/PTX |
| 512 | 8 | 19.88 | 20.87 | Assembly/PTX |
| 1,024 | 2 | 14.04 | 17.01 | Assembly/PTX |
| 1,024 | 4 | 21.35 | 26.43 | Assembly/PTX |
| 1,024 | 8 | 40.17 | 51.90 | Assembly/PTX |

Assembly/PTX has lower medians in 9 of these 9 width-256 settings.
The additional configurations below use accumulation one and have lower native
medians in 0 of 2 valid compiled comparisons. Each row retains its own geometry;
the odd S513/B16 case is separate from the S512 batch curve.

| Layers × width | Context | Device batch | Assembly/PTX ms/update | PyTorch eager ms/update | PyTorch compiled ms/update | Native latency comparison |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 512 | 1,024 | 8 | 61.17 | 97.65 | 58.28 | a remaining 5.0% native latency gap |
| 8 × 256 | 513 | 16 | 47.71 | 69.79 | — | gradient check failed |
| 16 × 512 | 512 | 8 | 119.64 | 168.60 | 117.96 | a remaining 1.4% native latency gap |

At `8/256/S513/B16`, the compiled PyTorch reference fails the unchanged gradient gate in fifteen tensors, so its timing is excluded. Native prechecks, the eager reference and the separate fully independent native training case pass; native and eager timings remain available.

[Samples](training-scaling.json), [CSV](training-scaling.csv) and
[numerical gates](training-scaling-validation.json) cover all 19 geometries.

Earlier accumulation curves use `Bdev=1,A=N`; device-batch curves use `Bdev=N,A=1`.
At effective batch eight, accumulation took 20.35 ms at S128 and 30.78 ms at S512;
the `bee6122` device-batch feature sweep measured 9.85 ms and 22.66 ms. Its separate
same-source one-repeat check measured 20.31→10.60 ms and 30.82→22.93 ms.
The [first-five training tables and plots](https://github.com/pagel-s/baremetalchat/blob/c26e927435a2c3df08459877991019833097f0b1/docs/scaling.md) remain fixed at their
published revision. Plot legends identify the batching, first-five and
accumulation baselines. Available GPU memory affects large-batch throughput: eligible runs retain more forward activations, and the runtime recomputes them when caching is unavailable.

## Paired follow-up measurements

One further Astra Ultra context evaluated 5 candidates and selected 4 assembly/PTX commits after the first 5 contexts selected 17 of 25 candidates.
The 7 paired 41-update comparisons against `c26e927` measure 1.003–1.204× throughput and preserve all four native gradient/optimizer images byte for byte. Small differences remain subject to timing variability.

| Depth/width/S/B/A | c26e927 ms | 3285b90 ms | Throughput ratio |
|---|---:|---:|---:|
| 8/256/128/8/1 | 9.47 | 9.35 | 1.012× |
| 8/256/256/8/1 | 12.59 | 12.41 | 1.014× |
| 8/256/512/8/1 | 20.30 | 19.94 | 1.018× |
| 8/256/1024/4/1 | 22.97 | 21.42 | 1.072× |
| 8/256/1024/8/1 | 48.22 | 40.20 | 1.199× |
| 4/128/37/3/2 | 3.19 | 3.18 | 1.003× |
| 4/512/1024/8/1 | 73.75 | 61.27 | 1.204× |

## Training timing and numerical checks

Training samples include forward, cross-entropy, backward, gradient handling
and both optimizer updates with GPU completion accounted for. Setup, asset
generation, assembly/linking, CUDA/JIT initialization, warmup and final checkpoint
writes are excluded. Native input reads/transfers and schedule handling remain
inside timing; PyTorch preuploads its input, target and schedule views.

Every retained timing record passes its mode's fresh loss/full-gradient gate.
Its optimizer check consumes recovered native gradients. The excluded compiled
S513/B16 reference retains its failed gate without a timing or ratio. The 17 separate whole-network
checks compute every gradient and optimizer step independently from initial
weights. Tolerances remain `rtol=0.005, atol=4e-7` for gradients,
`rtol=0.005, atol=3e-6` for optimizer state and `atol=2e-5` for mean loss.

Source `3285b90` passes 34 CPU tests, 17 fully independent training cases and 3 B3/A2/K3 production workflows through promotion, decode/replay and independent logits.
Coverage retains the prior fourteen cases and adds `4/1024/S2048/B2/A1/K1`
plus `16/512/S2048/B1/A1/K1` and `16/512/S512/B8/A1/K1`;
case-specific update counts remain in [Follow-up validation](batch-followup-validation.json).
The inherited strict `8/256/S256/B8/A1/K3` failure remains recorded: four gradient and nine parameter elements exceed unchanged tolerances, with byte-identical native states and losses against the retained control. It is excluded from positive counts.

The current scaling manifest retains compiler interruption/resume metadata. Every retained timing record completed its original numerical gate; partial samples and failure logs remain in the follow-up evidence.

## Native generation

These measurements compare initial weights at `c26e927` and `3285b90`, built
in separate immutable archives with B1/A1, seed 42 and identical prompts.
Each case retains one warmup and five alternating measured runs per revision.
Timing covers native process startup, model loading, CUDA/JIT initialization,
prefill, decode, greedy selection, output writes and teardown. Builds, manifest
preparation, output checks and independent references are outside timing.
Private CUDA caches are retained after the excluded warmups.

| Layers × width | Context | Prompt bytes | New bytes | c26e927 seconds | 3285b90 seconds | Throughput ratio |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 128 | 37 | 17 | 20 | 0.207 | 0.212 | 0.978× |
| 8 × 256 | 512 | 256 | 256 | 0.352 | 0.347 | 1.014× |
| 16 × 512 | 512 | 256 | 256 | 0.781 | 0.793 | 0.986× |
| 8 × 256 | 2,048 | 1,024 | 1,024 | 1.407 | 1.408 | 1.000× |

All token/logit bits match across revisions, warmups and measured runs. Separate
short F32 and generation-BF16 NumPy checks pass in each archived source.
These checks cover generation arithmetic; whole-model BF16 training remains
separate. Trained-checkpoint workflows are independently verified.
[Current inference samples](inference-comparison.json) and [Follow-up validation](batch-followup-validation.json)
retain full provenance. Ratios above are incremental against the PR21 merge.

## First-five inference and validation history

The earlier `7eb16b2` inference milestone compared against `bee6122`:

| Layers × width | Context | Prompt bytes | New bytes | bee6122 seconds | 7eb16b2 seconds | Throughput ratio |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 128 | 37 | 17 | 20 | 0.199 | 0.207 | 0.962× |
| 8 × 256 | 512 | 256 | 256 | 0.470 | 0.356 | 1.319× |
| 16 × 512 | 512 | 256 | 256 | 1.040 | 0.793 | 1.312× |
| 8 × 256 | 2,048 | 1,024 | 1,024 | 3.066 | 1.408 | 2.178× |

Its two S512 requests measured 1.31–1.32× throughput and its S2048 request 2.18×;
the short S37 request measured 0.96×. All outputs and short F32/generation-BF16
reference checks passed. The unchanged [first-five validation
report](batch-optimization-validation.json), field
`final_inference_revision_comparison`, preserves these initial-weight runs.

That source selected 17 commits from 25 candidates across 5 contexts,
passed 34 CPU tests, fourteen independent training cases and three B3/A2/K3
workflows, and retained exact states in seven K41 pairs. Its width-256 paired
throughput was 1.04–1.16× against `bee6122`, with 1.12× for 4/512 and 1.004×
for the small odd case. The strict S256/B8/K3 failure remained false.
Its separate Bash plan-reader fix passed 28 parser checks and a 16/512 promotion
with all eight frozen assets matching and training state unchanged.

The `7eb16b2` reference sweep encountered a Torch Dynamo segmentation fault while
compiling context 64, before that point’s compiled timing. A fresh-process resume
completed all remaining gates and samples, preserving the twenty completed
measurement records byte for byte. PTXAS autotuning warnings and both worker
logs remain in the retained five-context manifest; the selected compiled kernels pass their
original numerical gates.

## Earlier validation and numerical limits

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
[follow-up validation](batch-followup-validation.json) under
`validation_helpers`. The inference comparison harness is embedded there too.
The scaling harness archives the source, builds each geometry, checks its
one-update checkpoint, records completed updates, then runs the independent
eager and compiled vectorized references.

The original comparison and its raw data remain fixed. The
[milestone plot](training-progress.svg) retains every stage; scaling history
includes the twenty-four-, twenty-nine- and thirty-nine-context sweeps, the
simultaneous-batching implementation and the first five optimization contexts and this follow-up context.
