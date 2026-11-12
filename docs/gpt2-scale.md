# GPT-2 scale

Measured source `31ce395` on an RTX 4080 in F32 with TF32 disabled, physical batch one and accumulation one.

The 12-layer, width-768 model follows [GPT-2 Small’s configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json) for depth, width and 12 attention heads. baremetalchat’s 256-byte vocabulary and model components give it **86,508,434 parameters**. The 30-layer, width-576 model has **121,947,818 parameters** and tests a comparable parameter scale. Both start from seed 42. Context lengths count byte tokens.

The architecture uses RMSNorm, rotary/QK normalization, causal/windowed attention, ReLU², value embeddings, learned residual scalars, an untied head and Muon/AdamW.

![Training at GPT-2 scale](gpt2-scale.svg)

Medians retain all 90 samples per record: 30 updates across three repetitions after ten warmup updates. Shading shows the interquartile range. Ratios are PyTorch time divided by Assembly/PTX time.

| Layers / width | Parameters | Context | Assembly/PTX ms | PyTorch eager ms | PyTorch compiled ms | vs eager | vs compiled |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 / 768 | 86,508,434 | 128 | 73.35 | 98.31 | 82.41 | 1.340× | 1.124× |
| 30 / 576 | 121,947,818 | 128 | 108.49 | 160.42 | 123.28 | 1.479× | 1.136× |
| 12 / 768 | 86,508,434 | 1024 | 100.59 | 139.72 | 113.50 | 1.389× | 1.128× |
| 30 / 576 | 121,947,818 | 1024 | 146.22 | 217.65 | 171.88 | 1.489× | 1.175× |

Values above 1× favor Assembly/PTX. Raw samples, environment records, source hashes, reproduction scripts and all numerical outcomes are in [JSON](gpt2-scale.json); [CSV](gpt2-scale.csv) contains one row per measurement.

Timing covers forward, backward and optimizer updates. Dataset preparation, process setup, JIT compilation, warmup and final checkpoint writes are excluded. Ordinary per-step input loading and runtime transfers remain inside the native measurements; PyTorch uploads prepared input windows before timing. Every build, numerical check and timed run shares an exclusive resource lock.

Numerical coverage includes 8 fully independent trajectories from identical initial weights. The benchmark separately checks one-step gradients for each PyTorch mode, then uses native gradients to isolate optimizer agreement. These scopes remain distinct.

| Layers / width | Context | Updates | Fully independent result | Failed tensor/field pairs | Failed elements |
|---|---:|---:|---|---:|---:|
| 12 / 768 | 128 | 1 | Pass | 0 | 0 |
| 12 / 768 | 1024 | 1 | Pass | 0 | 0 |
| 12 / 768 | 128 | 3 | Pass | 0 | 0 |
| 12 / 768 | 1024 | 3 | Pass | 0 | 0 |
| 30 / 576 | 128 | 1 | Pass | 0 | 0 |
| 30 / 576 | 1024 | 1 | Pass | 0 | 0 |
| 30 / 576 | 128 | 3 | Pass | 0 | 0 |
| 30 / 576 | 1024 | 3 | Pass | 0 | 0 |

All 8 independent cases pass the original tolerances. Each report’s update count appears in the table. Initial-update and multi-update coverage remain distinct.

2 earlier 30-layer attempts stopped during build or native execution under storage quota pressure. They reached no numerical comparison. Their original errors and logs, the lossless build-artifact relocation manifest and the subsequent independent retry reports remain in the JSON. Execution failures are counted separately from numerical outcomes.

The compiled 30/576/S1024 reference stopped with SIGSEGV during checkpoint-check compilation before timing. Resuming the missing compiled record and remaining native record completed the sweep with the same benchmark source, cache, tolerances and timing budget. All ten previously completed timing records remain byte-identical; the crash log and preservation proof are retained in the JSON.

These are correctness and performance smoke tests on a repeated byte corpus. Language quality, held-out loss and a complete training run require separate evaluation. Earlier numerical boundaries remain in the [history](performance-history.md) and [hardening report](hardening.md).
