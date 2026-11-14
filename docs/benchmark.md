# Benchmark methods

The benchmarks compare complete training updates for the same byte-transformer
family in assembly/PTX, PyTorch eager and compiled PyTorch. Each retained record
identifies its source, model dimensions, sequence length, actual physical batch,
accumulation, optimizer schedule and numerical check.

The core comparison uses five model sizes with context 128, physical batch one
and accumulation one. Separate sweeps vary sequence length, physical batch and
GPT2-scale geometry. [Current results](scaling.md) and [GPT2-scale results](gpt2-scale.md)
link their complete samples. The [headline comparison](training-baseline.svg)
combines the original model/mode measurements with the [current gpt.ptx core
measurements](training-current.json). The [earlier core data](training-comparison.json)
retain the matched PyTorch runs from revision `418b71f`.
The original [SVG](training-performance.svg), [JSON](training-performance.json)
and [CSV](training-performance.csv) remain unchanged.

Refreshed metric panels use **↓ Lower is better** for update time and
**↑ Higher is better** for throughput. Initial/final overlays match actual
physical geometry; missing baseline points are not fabricated.

## Conditions

- NVIDIA GeForce RTX 4080, 16 GB; Intel Core i9-13900K; Linux x86-64.
- F32 model, gradients, optimizer state and arithmetic; TF32 disabled.
- Dense AdamW and the repository's five-polynomial Muon update, including
  factored second moments and cautious weight decay.
- Matching prepared initial weights, token windows and optimizer schedules.
- Three repetitions per mode and geometry, each starting from the same weights
  and zero optimizer state, with ten warmup and thirty measured updates.
- An exclusive resource lock, CPUs 0–15 and one CPU/compiler thread; native and
  reference processes run sequentially.

Raw reports identify exact software versions, source files and helper hashes.
Core/GPT2 measurements use a repeated byte corpus of the selected context
length. Physical-batch and sequence sweeps use the recorded fixed-seed corpus
and dataloader windows. Language-quality runs use their separately documented
real-text splits and full training horizon.

The compiled reference applies `torch.compile(fullgraph=True)` to the model
and optimizer update. Compilation occurs before measured samples. Physical
batch `Bdev` counts independent sequences processed together; accumulation `A`
counts device batches per optimizer update. Tokens per update are
`sequence_length × Bdev × A`. Current physical-batch comparisons use `A=1` and
preserve each sequence's causal boundary and position indices.

## Timing boundaries

Each sample covers a completed forward pass, mean cross-entropy, backward pass,
gradient handling and both optimizer updates. CPU wall-clock timers account for
CUDA completion, following [PyTorch's CUDA timing guidance](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution).

Data preparation, asset generation, assembly/linking, setup uploads, CUDA/JIT
initialization, PyTorch compilation, warmup and final checkpoint writes occur
outside the samples. Native timing also excludes timing-log writes and console
loss reporting. Native per-step window reads, schedule handling and host/device
handoffs remain inside timing; PyTorch has prepared input, target and schedule
views resident on the GPU before timing.

The native `BENCHMARK=1` build emits `STEP_NS` markers. A build of
`warmup + samples + 1` updates measures the middle updates and discards the
first `warmup - 1` markers, aligning measured work with PyTorch updates 11–40.
Medians use all ninety samples. The sample arrays support inspection of timing
variation; rounded chart values are not additional measurements.

## Numerical checks

For every timed geometry, a fresh one-update native run supplies a checkpoint.
Each reference mode must pass the initial loss and full-gradient checks. The
optimizer check then consumes recovered native gradients and compares
parameters, first moments and second moments. This isolates optimizer arithmetic
from independent gradient rounding.

Separate full trajectories use the reference's own gradients and optimizer
state on every update from identical initialization. On source `418b71f`, 40 of
46 independent F32 trajectories pass under the original tolerances and six
retain strict numerical discrepancies. The [current comparison](training-optimization.md)
reports the expanded audit. Earlier complete tensor reports remain
separate from benchmark optimizer-isolation checks, exact-prior local checks
and F64 diagnostics in [final validation](final-four-validation.json).

Tolerances are `rtol=0.005, atol=4e-7` for gradients,
`rtol=0.005, atol=3e-6` for parameters and moments, and `atol=2e-5` for mean loss.
Failed completed trajectories retain those outcomes. Compiler or storage
interruptions are execution failures. A mode whose benchmark gate fails has no
published timing or speed ratio.

## Reproduce

Use a clean checkout of the source recorded by the result being reproduced.
Prepare a separate Python 3.12 validation environment:

```bash
python3.12 -m venv /tmp/gpt.ptx-bench
/tmp/gpt.ptx-bench/bin/python -m pip install numpy==2.5.4 matplotlib==3.11.2
/tmp/gpt.ptx-bench/bin/python -m pip install torch==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

Run the normal batch-one model-size sweep:

```bash
flock -x /tmp/bmc-opt-gpu.lock taskset -c 0-15 env \
  BENCHMARK_PYTHON=/tmp/gpt.ptx-bench/bin/python \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TORCHINDUCTOR_COMPILE_THREADS=1 \
  DEVICE_BATCH_SIZE=1 D24_GRAD_ACCUM_STEPS=1 \
  BENCHMARK_CONTEXT=128 BENCHMARK_WARMUP=10 \
  BENCHMARK_STEPS=30 BENCHMARK_REPEATS=3 BENCHMARK_COMPILE=1 \
  bash build/benchmark.sh
```

`BENCHMARK_SIZES='4:128 8:256'` selects a shorter sweep. Change
`BENCHMARK_CONTEXT` to measure a different context. The command makes an isolated
source copy and retains logs, validation results, raw samples, CSV and figures.
Run it from the baseline's recorded revision to reproduce the baseline workload;
a newer checkout measures that checkout.

The `reproduction_helpers` field in [final validation](final-four-validation.json)
embeds the exact external physical-batch comparator, independent trajectory
oracle, language-quality helpers and renderer. Their arguments and lock ownership
are recorded with the results. These validation tools are separate from the
native training/inference execution stack.
