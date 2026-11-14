# GPT2-scale training

The measurements use F32 arithmetic with TF32 disabled on an NVIDIA RTX 4080,
physical batch one and accumulation one. Context lengths count byte tokens.

| Model | Layers | Width | Parameters | Contexts |
|---|---:|---:|---:|---|
| GPT2-small geometry | 12 | 768 | 86,508,434 | 128, 1,024 |
| Comparable parameter scale | 30 | 576 | 121,947,818 | 128, 1,024 |

The first model shares [GPT-2 Small's depth, width and head count](https://huggingface.co/openai-community/gpt2/blob/main/config.json).
The repository uses a 256-byte vocabulary, RMSNorm, rotary/QK normalization,
causal/windowed attention, ReLU², value embeddings, learned residual scalars,
an untied head and Muon/AdamW. Each measurement starts from seed-42 initialization.

![Initial and optimized training at GPT2 scale](gpt2-scale.svg)

The panels show update time **↓ Lower is better** and throughput **↑ Higher is
better** at both contexts. The latest gpt.ptx measurements use `f24ff06`, with
the same inputs as the earlier sweeps. Initial overlays use matching GPT2-scale
measurements from their recorded source. The original five-size parameter
baseline remains a separate comparison. [Initial-comparison data](training-initial-comparison.json)
records the selected rows and coverage.

The table below preserves the matched comparison from `418b71f`. The
[current JSON](training-current.json) and [CSV](training-current.csv) contain the
four new gpt.ptx timings and samples.

| Layers × width | Context | Assembly/PTX ms ↓ | PyTorch eager ms ↓ | PyTorch compiled ms ↓ | Throughput vs compiled ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 × 768 | 128 | 75.927 | 101.364 | 84.722 | 1.12× |
| 30 × 576 | 128 | 110.818 | 168.783 | 126.263 | 1.14× |
| 12 × 768 | 1024 | 102.080 | 142.736 | 115.983 | 1.14× |
| 30 × 576 | 1024 | 145.174 | 222.631 | 177.168 | 1.22× |

Assembly/PTX has a lower median update time than compiled PyTorch in 4 of 4 matched settings; throughput ratios range from 1.12× to 1.22×.

Every median uses ninety samples: three repetitions of ten warmup and thirty
measured updates. [JSON](gpt2-scale.json) and [CSV](gpt2-scale.csv) retain all
modes, samples, source identities and environment details. A throughput ratio
above 1× favors native code.

Timing covers forward, cross-entropy, backward, gradient handling and optimizer
updates. Setup, compilation, warmup and final checkpoint writes are excluded.
Native per-step input loading and transfers remain inside timing; PyTorch
preuploads prepared windows and schedule views. Builds, validation and timing
share one resource lock and CPUs 0–15. [Benchmark methods](benchmark.md) give
the complete protocol and reproduction command.

## Numerical verification

Final strict trajectory outcomes: 4 of 4 final large-model independent F32 trajectory checks pass under the original tolerances.
Each completed trajectory computes its own gradients and optimizer updates
from identical initialization. Update counts and full tensor outcomes remain
in [final validation](final-four-validation.json), with unchanged tolerances.
Execution interruptions are recorded separately from numerical failures.

The benchmark also checks each mode's independent one-step loss and full
gradients, then supplies native gradients to the optimizer isolation check.
This is a distinct check from a full own-gradient trajectory. The completed
[language experiment](scaling.md#language-training-and-held-out-loss) uses the
smaller 8-layer, width-256 model; the GPT2-scale measurements here establish
these models' recorded performance and numerical coverage.

The `reproduction_helpers` field in [final validation](final-four-validation.json)
contains the exact external verification and publication helpers. The normal
batch-one sweep can also be run with `build/benchmark.sh`, setting
`BENCHMARK_SIZES='12:768 30:576'` and `BENCHMARK_CONTEXT=128` or `1024`.
