# Training performance

The scaling comparison measures the same byte-transformer family with assembly/PTX,
PyTorch eager and `torch.compile`. Model depth and width increase together while
context stays at 128 bytes and batch size stays at one.

![Training performance by model size](training-performance.svg)

The [raw measurements](training-performance.json) contain every timed sample,
per-run groups, validation errors and software versions. The
[CSV summary](training-performance.csv) provides one row per implementation and
configuration.

New and updated figures label each metric with **↓ Lower is better** or
**↑ Higher is better**. Historical figures retain their original presentation.

Measured on 2026-11-11 at source revision `f81e78d`. Compiled PyTorch is 2.1–6.9× faster in this sweep.

| Layers × width | Parameters | Assembly/PTX ms/step | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 10.87 | 12.17 | 5.16 |
| 6 × 192 | 2.90M | 22.79 | 20.50 | 8.10 |
| 8 × 256 | 6.68M | 46.16 | 25.79 | 10.86 |
| 12 × 384 | 22.02M | 136.53 | 36.81 | 22.31 |
| 16 × 512 | 51.64M | 335.85 | 69.83 | 48.62 |

All entries are median milliseconds per complete training step. The gap
increases with model size. These results identify performance work in the
current implementation; they describe this model family and configuration.


## Conditions

- NVIDIA GeForce RTX 4080, 16 GB; driver 595.99.02.
- Intel Core i9-13900K, Linux x86-64.
- PyTorch 2.11.0+cu128; NumPy 2.5.4; Matplotlib 3.11.2.
- F32 model, gradients, optimizer state and arithmetic; TF32 disabled.
- Dense AdamW and the repository's five-polynomial Muon update, including its
  factored second moments and cautious weight decay.
- Identical prepared initial weights, token windows and optimizer schedules.
- A repeated 128-byte input sequence fixes the workload across iterations.
- Three repetitions per implementation and size. Each repetition starts from
  the same weights and zero optimizer state, warms up for ten steps, then
  measures thirty complete training steps.

The PyTorch reference implements this model and its optimizer rules using tensor
operations. The compiled curve applies default `torch.compile(fullgraph=True)`
to the model and optimizer update. Compilation occurs during warmup; successful
full-graph execution is required.

## Timing boundaries

Each sample covers a completed forward pass, mean cross-entropy, backward pass,
gradient handling and both optimizer updates. CPU wall-clock timers bracket CUDA
completion, following PyTorch's [CUDA timing guidance](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution).

Data preparation, asset generation, assembly/linking, GPU uploads during setup,
CUDA context/JIT initialization, PyTorch compilation, warmup and final checkpoint
writes occur outside the samples. Assembly timing also excludes the timing log
write and console loss reporting.

The assembly implementation retains its ordinary per-step window reads, schedule
reads and host/device handoffs. PyTorch has input windows and schedule tensors
resident on the GPU before timing. These are measurements of the current training
implementations. The plot shows parameter scaling for this F32, batch-one family;
other precisions, batches and contexts need their own measurements.

Assembly timing uses a dedicated `BENCHMARK=1` build with a unique `STEP_NS`
marker. A build of `warmup + samples + 1` steps times middle steps; the first
`warmup - 1` markers are discarded. The measured steps therefore align with
PyTorch's steps 11 through 40. Medians use all ninety samples; shading shows the
interquartile range.

## Numerical checks

For every geometry, a fresh one-step assembly run supplies the comparison
checkpoint. Both eager and compiled PyTorch must reproduce initial loss and
every dense gradient tensor. Optimizer checks then feed identical recovered
gradients into each implementation and compare parameters, first moments and
second moments. This separates optimizer arithmetic from small gradient-rounding
differences. The raw records include the maximum errors and validation mode.

## Reproduce

Prepare a separate benchmark environment with Python 3.12:

```bash
python3.12 -m venv /tmp/baremetalchat-bench
/tmp/baremetalchat-bench/bin/python -m pip install numpy==2.5.4 matplotlib==3.11.2
/tmp/baremetalchat-bench/bin/python -m pip install torch==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128

BENCHMARK_PYTHON=/tmp/baremetalchat-bench/bin/python \
  bash build/benchmark.sh
```

The command creates an isolated source copy and retains logs, validation results,
raw samples, CSV and SVG/PNG plots in a timestamped output directory. Commit
tracked source changes first so the recorded revision identifies the source.

Choose a shorter sweep or different measurement counts through environment
variables:

```bash
BENCHMARK_PYTHON=/tmp/baremetalchat-bench/bin/python \
BENCHMARK_SIZES='4:128 8:256' BENCHMARK_CONTEXT=128 \
BENCHMARK_WARMUP=10 BENCHMARK_STEPS=30 BENCHMARK_REPEATS=3 \
  bash build/benchmark.sh
```
