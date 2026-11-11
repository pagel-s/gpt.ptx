# Performance history

Each milestone measures complete F32 training steps on the same RTX 4080,
with batch size one and context 128 bytes. Data preparation, setup, compilation,
warmup and final checkpoint writes are excluded. Each geometry has three
repetitions of ten warmup steps followed by thirty measured steps; table values
are medians over ninety samples.

![Training performance milestones](training-progress.svg)

| Layers × width | Parameters | Original ms | After five agents ms | After twenty-four agents ms | After twenty-nine agents ms | Latest speedup |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 10.97 | 5.50 | 2.52 | 2.49 | 4.41× |
| 6 × 192 | 2.90M | 22.84 | 10.67 | 4.61 | 4.47 | 5.11× |
| 8 × 256 | 6.68M | 46.24 | 18.67 | 8.05 | 8.18 | 5.65× |
| 12 × 384 | 22.02M | 136.75 | 56.04 | 22.41 | 21.88 | 6.25× |
| 16 × 512 | 51.64M | 335.63 | 120.23 | 42.67 | 41.87 | 8.02× |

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

The eleven-agent milestone is `2bddb4e`. It adds asynchronous backward staging,
small symmetric matrix products, balanced Gram partitions, parallel variance
reduction and a complete Muon graph. Per-step device inputs refresh schedule
values and the current gradient allocation before replay. All five numerical
gates, all 32 CPU tests and all three production workflows passed on the combined
revision. Separate 41-step checks verified exact state preservation for the
backward/product and complete-graph changes; forced graph failure also passed.

Inference gained shared attention scores and a dedicated single-row matrix
kernel. At `1dd28b6`, an 8-layer, width-256 model generated 32 bytes from a
64-byte prompt in a median **0.33 seconds**, versus **0.50 seconds** at `6e4a3be`.
Five interleaved runs used context 128 and CPUs 0–15; complete CLI time includes
setup and prompt prefill. Generated tokens matched, with maximum logit difference
`2.62e-6`. Kernel checks also covered context lengths through 2,048 and partial
matrix dimensions. These samples and their source revisions are in the raw
history record.

The fourteen-agent milestone is `80d5682`. Vector forward tiles, bounded hidden
snapshots and SSE2 gradient loops reduce repeated work. Attention kernels use
vector staging and register reductions; split-K matrix products and measured
Gram dispatch accelerate Muon. Hidden snapshots use at most 8 MiB and retain
the replay path for larger footprints. All five numerical gates, all 32 CPU
tests and all three production workflows passed on the combined revision.
Independent checks passed 414 finite-difference probes on the merged cache path
and another 96 at context 37 on the attention patch. Split-product checks over
41 steps retained identical final loss records; maximum per-tensor relative L2
state difference was `1.44e-5` against the earlier control. The split changes
F32 summation grouping.

The seventeen-agent milestone is `af597e3`. Resident gradient reduction and
exact power-of-two averaging reduce host work; K16 asynchronous product staging
and cache policy reduce Muon shared-memory costs. Compact symmetric Gram grids
launch only the required triangle, with measured tile selection. The combined
revision passed all five numerical gates, all 32 CPU tests and all three
production workflows. The selected changes separately passed byte-exact
41-step parameter and optimizer-state comparisons. All historical curves use
batch one and context 128; batch-size and sequence-length sweeps are separate.

The nineteen-agent milestone is `df67cc2`. A bounded 64 MiB activation cache
avoids repeated block reconstruction, and warp-aligned ownership accelerates
wide Muon products. The combined revision passed all five numerical gates,
32 CPU tests and three production workflows. The smallest model's timing
increased in this sweep; the other four decreased. Each point retains its
ninety samples.

Multi-step validation found that terminal FC reconstruction could retain the
previous pass's layer-zero parameter binding. Restoring owned terminal bindings
before backward entry corrects this. Cache and identically corrected control
produce byte-identical complete states and gradients after 41 steps on all five
models. Independent small-model trajectories through 41 steps pass the original
tolerances. A fully independent large-model trajectory accumulates F32 drift
and fails 228 elementwise checks in 26 tensor/field pairs; a final step seeded
from the native step-40 state passes every original tolerance. The raw history
records both results, including per-tensor failures. Tolerances are unchanged.

The twenty-four-agent milestone is `2a41b13`. Five fresh contexts used at most
five candidates each, with 5, 4, 4, 5 and 5 attempts respectively. Selected
changes add asynchronous partial-row products, accumulation over independent
contexts, bounded long-sequence snapshots with allocation fallback, register
attention reductions and deterministic device embedding-gradient accumulation.
Resident gradient means feed AdamW directly. Implementation changes are confined
to assembly, assembly includes and PTX.

The combined source passed all five one-step loss, full-gradient and complete
optimizer-state gates, all 32 CPU tests and all three production workflows at
accumulation eight. Fully independent three-update comparisons also passed at
`4/128/S37/A3`, `8/256/S512/A2` and `16/512/S1024/A1`. Selected patches separately
retained byte-identical 41-step native states in their paired checks; forced
optional-allocation failures exercised the replay and host-staging fallbacks.

An independent two-update `4/128/S32/A64` trajectory exceeds the original
elementwise parameter tolerance for WTE, with maximum absolute difference
`7.5506e-5`; loss, gradients and moments pass. Checking independent gradients
and then feeding native gradients to the reference optimizer passes both
updates, with maximum parameter error `1.49e-8`. This result and the earlier
large-model 41-step drift remain recorded numerical limits.

The twenty-four-agent [combined numerical records](https://github.com/pagel-s/baremetalchat/blob/a0b7a3a186ea15229dbbe9daf1d51ce682b58ecb/docs/training-validation.json)
remain available at their published revision.

The final milestone and fresh PyTorch comparisons run after all optimizer jobs
stop. One exclusive lock serializes builds, validation and measurements, and
both implementations use CPUs 0–15. Earlier historical sweeps serialized GPU
work but did not all fix CPU affinity. Every curve retains all ninety samples,
including slower first repetitions. The [current scaling report](scaling.md)
contains fresh PyTorch measurements, sequence and effective-batch sweeps.

The twenty-nine-agent milestone is `d994d5b`. Five fresh contexts used 5, 5, 4,
5 and 3 attempts. Four contributed selected changes; score/probability variants
produced no reliable full-update gain and were rejected. Register tiles improve
attention value and column-reduction products; vector shared reads improve
weight and input gradients. Larger and rectangular forward tiles are selected
for measured output-grid sizes. F32 accumulation order is preserved.

The final combined source passed all five model-size gates and thirteen scaling
geometries against eager and compiled PyTorch, retaining ninety samples per mode
and point. Four independent K3 trajectories passed at odd, long and accumulated
contexts, alongside 32 CPU tests and all three production workflows at
accumulation eight. Selected changes separately passed exact 41-step native
gradient and complete-state comparisons. The current reports retain the complete
per-tensor independent results.

Long-context throughput increased about 18–21% at lengths 1,024–2,048, and about
22% at length 512 with effective batch eight, against the previous measured
state. The [scaling plots](scaling.md) include the previous assembly/PTX curves;
[scaling history](training-scaling-progress.json) preserves both complete sweeps.
Compiled PyTorch remains faster at length 2,048 and larger device batches.

Short-model timings are multimodal: identical source and binary under both
labels showed an apparent 6% timing difference at 6 layers, width 192. A longer
100-update warmup did not consistently remove it. Original, repeated and A/A
diagnostics remain retained; published curves keep all ninety W10/N30/R3 samples.
The eight-layer context-128 point increased slightly in this sweep. Tiny changes
in historical short-model points should therefore be interpreted with their
timing variability.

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
