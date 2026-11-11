# Performance history

Each milestone measures complete F32 training steps on the same RTX 4080,
with batch size one and context 128 bytes. Data preparation, setup, compilation,
warmup and final checkpoint writes are excluded. Each geometry has three
repetitions of ten warmup steps followed by thirty measured steps; table values
are medians over ninety samples.

![Training performance milestones](training-progress.svg)

| Layers × width | Parameters | Original ms | After five agents ms | After eight agents ms | Latest speedup |
|---|---:|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 10.97 | 5.50 | 4.14 | 2.65× |
| 6 × 192 | 2.90M | 22.84 | 10.67 | 8.26 | 2.76× |
| 8 × 256 | 6.68M | 46.24 | 18.67 | 13.00 | 3.56× |
| 12 × 384 | 22.02M | 136.75 | 56.04 | 32.78 | 4.17× |
| 16 × 512 | 51.64M | 335.63 | 120.23 | 69.92 | 4.80× |

Measured on 2026-11-11. The original assembly control is revision `f3ec95c`;
the first-five milestone is `0f98954`. The latter combines selected forward,
backward, Muon, memory-residency and attention/normalization changes. Every
geometry passed the independent PyTorch loss, full-gradient and complete
optimizer-state checks. Production workflow checks additionally cover three
training steps, checkpoint promotion and both inference modes.

The eight-agent milestone is `6e4a3be`. It adds asynchronous matrix products,
symmetric split-K Gram kernels, reusable CUDA graphs over persistent optimizer
scratch, bounded allocation reuse and resident optimizer inputs. The Gram
reduction groups F32 sums across four partitions; precision and optimizer
operations remain F32. All five geometries passed the independent loss,
full-gradient, parameter and optimizer-state checks. The combined revision also
passed all 32 CPU tests and all three production workflows, including independent
decode/replay logit checks. Graph-capture failure and allocation-retry paths were
separately fault-injected before integration.

The gray PyTorch curve retains the compiled reference from the original
`f81e78d` comparison. It uses the same model, optimizer, precision, batch and
context, with ninety measured samples per geometry. Its measurements remain
fixed while new assembly/PTX milestones are added. Shading shows each series'
interquartile range. The right panel compares each assembly milestone with the
original assembly control.

[Raw samples and provenance](training-progress.json) retain every series and
the source benchmark metadata. [CSV summaries](training-progress.csv) contain
the displayed values. The [original plot](training-performance.svg),
[original raw measurements](training-performance.json) and
[original methodology](benchmark.md) remain available.
