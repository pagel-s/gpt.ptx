# Performance history

Each milestone measures complete F32 training steps on the same RTX 4080,
with batch size one and context 128 bytes. Data preparation, setup, compilation,
warmup and final checkpoint writes are excluded. Each geometry has three
repetitions of ten warmup steps followed by thirty measured steps; table values
are medians over ninety samples.

![Training performance milestones](training-progress.svg)

| Layers × width | Parameters | Original ms | After five agents ms | Speedup |
|---|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 10.97 | 5.50 | 1.99× |
| 6 × 192 | 2.90M | 22.84 | 10.67 | 2.14× |
| 8 × 256 | 6.68M | 46.24 | 18.67 | 2.48× |
| 12 × 384 | 22.02M | 136.75 | 56.04 | 2.44× |
| 16 × 512 | 51.64M | 335.63 | 120.23 | 2.79× |

Measured on 2026-11-11. The original assembly control is revision `f3ec95c`;
the first-five milestone is `0f98954`. The latter combines selected forward,
backward, Muon, memory-residency and attention/normalization changes. Every
geometry passed the independent PyTorch loss, full-gradient and complete
optimizer-state checks. Production workflow checks additionally cover three
training steps, checkpoint promotion and both inference modes.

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
