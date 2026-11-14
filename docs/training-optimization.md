# Training optimization

![Median training update time before and after optimization](training-optimization.svg)

The largest measured gain is **2.05× throughput** for the 121.95M model at
sequence length 1,024 and physical batch four. Backward reuses saved layer
inputs, removing 196 forward block replays per microbatch in that configuration.
Its optional cache adds 270 MiB of requested GPU memory; if admission or
allocation fails, backward uses the existing replay path. The expanded cache
applies to eligible FP32 physical batches of 2–8 sequences, with sequence length
at most 1,024, width at most 768, and a 320 MiB cap. Other cache policies are unchanged.

| Model (depth × width) | Sequence | Physical batch | Accumulation | Baseline ms ↓ | Optimized ms ↓ | Speedup ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 × 576 | 128 | 1 | 1 | 110.59 | 98.89 | 1.12× |
| 30 × 576 | 1,024 | 1 | 1 | 147.57 | 135.32 | 1.09× |
| 30 × 576 | 1,024 | 4 | 1 | 750.18 | 365.10 | 2.05× |
| 30 × 576 | 1,024 | 1 | 8 | 588.01 | 577.11 | 1.02× |
| 12 × 768 | 128 | 1 | 1 | 73.80 | 73.15 | 1.01× |
| 12 × 768 | 1,024 | 1 | 1 | 100.35 | 99.82 | 1.01× |
| 12 × 768 | 1,024 | 4 | 1 | 325.48 | 242.72 | 1.34× |
| 8 × 256 | 256 | 8 | 1 | 12.33 | 12.32 | 1.00× |
| 4 × 832 | 129 | 1 | 1 | 37.22 | 31.96 | 1.16× |
| 16 × 768 | 1,023 | 3 | 2 | 812.74 | 580.52 | 1.40× |

The baseline is [`72189f5`](https://github.com/pagel-s/gpt.ptx/commit/72189f5b314dcee3fdafbc830ec902ad4423ef2d),
the main revision dated 14 November 2026 at 05:24 UTC. Both versions were timed
on 14 November 2026 on an RTX 4080, using FP32 with TF32 disabled, the same
Tiny Shakespeare training tokens, and seed 42. Each version and setting has
three repeats of 30 timed updates after 10 warmup updates. Timing covers input
loading and transfers, forward, backward and both optimizers. Preparation,
setup, warmup and final checkpoint writes are excluded. Differences below 1%
are effectively unchanged for these measurements.

All four final optimizer and gradient files matched bit for bit in every timed
pair. The independent trajectory audit records 49 strict passes and 10 exact
reproductions of baseline discrepancies in 59 cases, with unchanged tolerances
and no new observed numerical regressions. All 34 CPU tests, two exact resume
checks and the batch-four promotion and generation workflow passed.

[Timing CSV](training-optimization.csv) · [Raw timing samples and per-case audit](training-optimization.json) · [Earlier benchmark protocol](benchmark.md)
