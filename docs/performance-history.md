# Performance history

Each milestone measures complete F32 training steps on the same RTX 4080,
with batch size one and context 128 bytes. Data preparation, setup, compilation,
warmup and final checkpoint writes are excluded. Each geometry has three
repetitions of ten warmup steps followed by thirty measured steps; table values
are medians over ninety samples.

![Training performance milestones](training-progress.svg)

| Layers × width | Parameters | Original ms | 5 agents ms | 24 agents ms | 29 agents ms | 39 agents ms | Batch optimization ms | Batch optimization 2 ms | Latest speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 × 128 | 0.92M | 10.97 | 5.50 | 2.52 | 2.49 | 2.10 | 1.91 | 2.10 | 5.214× |
| 6 × 192 | 2.90M | 22.84 | 10.67 | 4.61 | 4.47 | 3.99 | 3.69 | 3.75 | 6.086× |
| 8 × 256 | 6.68M | 46.24 | 18.67 | 8.05 | 8.18 | 7.32 | 7.10 | 7.10 | 6.513× |
| 12 × 384 | 22.02M | 136.75 | 56.04 | 22.41 | 21.88 | 19.75 | 19.00 | 19.05 | 7.179× |
| 16 × 512 | 51.64M | 335.63 | 120.23 | 42.67 | 41.87 | 37.46 | 36.61 | 36.61 | 9.169× |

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

These historical milestones and fresh PyTorch comparisons run after all optimizer jobs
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
At that milestone, compiled PyTorch remained faster at length 2,048 and larger
effective batches measured with `Bdev=1,A=N`.

Short-model timings are multimodal: identical source and binary under both
labels showed an apparent 6% timing difference at 6 layers, width 192. A longer
100-update warmup did not consistently remove it. Original, repeated and A/A
diagnostics remain retained; published curves keep all ninety W10/N30/R3 samples.
The eight-layer context-128 point increased slightly in this sweep. Tiny changes
in historical short-model points should therefore be interpreted with their
timing variability.

The thirty-nine-context milestone is `37387ef`. Ten fresh contexts used
4, 5, 4, 4, 3, 3, 4, 2, 4 and 4 candidates respectively; nine contributed
selected changes. Five intervening hardening contexts are separate from this
optimization count. Selected work retains forward intermediates and attention
probabilities, reads backward inputs through owned-cache views, replays resident
forward submissions, compacts attention grids and output stores, parallelizes
scalar reconstruction and fuses ordered gradient and Gram reductions.

The combined source passes all five model-size and thirteen scaling comparisons
against eager and full-graph compiled PyTorch, with ninety samples per mode and
point. It also passes 32 CPU tests, three A8/K3 production workflows and thirteen
fully independent K1/K3 checks. Three fresh paired K41 comparisons preserve all
four final gradient/optimizer images byte for byte. Those pairs confirm about
58% more throughput at context 2,048 and 18% at context 512/effective batch eight
against the merged hardening baseline.

A source audit identified a sparse-output dispatch mismatch with optional BF16
MMA consumers. Explicit F32 guards fix it; 32 dispatch configurations preserve
all F32 expansions, and actual poison-consumer controls demonstrate finite
full-output MMA and exact sparse F32 behavior. The cache-view ownership review
found no additional concrete issue. Temporary-storage failures were retried on
unchanged sources after retiring completed generated assets; their raw failure
logs and partial samples remain recorded.

New strict K3 failures at `6/192/S65/A3`, `4/128/S129/A3` and
`8/256/S1024/A1` reproduce byte-identically on immutable controls. They join the
previous long-trajectory, A64 and wide-head limits, with no tolerance changes.
The [current validation record](training-validation.json) preserves earlier
reports, all ten ledgers and 233 raw reports. Model-quality comparisons still
require held-out evaluation.

At the thirty-nine-context milestone, compiled PyTorch has higher latency on
every tested batch-one model size and sequence length, and lower latency at most
larger effective batches. Historical small-model timing variability remains a
limitation when attributing tiny changes to code.

Simultaneous device batching is implemented at `bee6122`. Dense operations use
all `B*S` token rows together; attention uses compact independent `[B,H,S,S]`
slices and per-sequence positions. The implementation passes 34 CPU tests,
77 attention component checks, nine fully independent training comparisons and
three B3/A2/K3 production workflows, including checkpoint promotion and both
inference modes with independent logits.

The feature milestone’s ninety-sample sweep reduces batch-eight update times from the preceding
published 20.35 ms to 9.85 ms at context 128, and from 30.78 ms to 22.66 ms at
context 512. Fresh compiled PyTorch takes 11.11 ms and 21.75 ms respectively.
The batch figure retains the preceding accumulation curve; these earlier scaling
milestones remain in the [scaling history](training-scaling-progress.json).
A separate same-source paired smoke confirms the batching gain. The
[batching report](batching-validation.json) preserves its samples, complete
independent gates and a failed PyTorch compiler attempt whose fresh-process
resume completed every remaining point. The [current scaling report](scaling.md)
gives each setting and physical batch configuration.

The five-context batch-optimization milestone is `7eb16b2`. Five fresh Astra Ultra
contexts used five candidates each and selected 17 assembly/PTX commits. Selected
work improves ordered attention tiles, dense-product staging and register tiles,
forward normalization, fused cross-entropy, decode input transfers, grouped
projections/rotary launches and ordered KV-cache attention. Rejected exactness
and performance candidates remain in the ledgers.

The combined source passes 34 CPU tests, three B3/A2/K3 production workflows,
fourteen fully independent training cases and all five model-size plus seventeen
scaling comparisons against eager and compiled PyTorch. Each training timing
retains ninety samples. Seven alternating K41 native comparisons preserve all
four gradient and optimizer images byte for byte. Width-256 batch throughput
increases about 4–16% against the merged batching source; the 4/512 wide case
gains about 12%, and the small odd-length case is near-neutral. The new model-size
and scaling sweeps share the same frozen source and preserve every old milestone.

A strict `8/256/S256/B8/A1/K3` failure remains recorded: four gradient elements
and nine parameter elements exceed the original tolerances. The final source
reproduces its immutable parent’s native states and loss records byte for byte.
The one-update case passes. This failure remains excluded from positive counts;
tolerances are unchanged. Earlier long-trajectory, A64 and wide-head limits remain
in the historical reports.

Complete native inference requests preserve identical tokens and logit bits.
The two context-512 models measure 1.31–1.32× throughput and the context-2,048
model 2.18× against `bee6122`; the short context-37 request measures 0.96×.
One warmup and five alternating measured repetitions per revision are retained.
Separate F32 and generation-BF16 logits pass independent references. These are
initial-weight timings; the trained-checkpoint workflows remain separately verified.

A separate Bash promotion fix handles uutils `od` splitting long checkpoint-plan
rows at internal buffer boundaries. It passes 28 parser checks and an actual
16-layer/width-512 trained-checkpoint promotion, preserving frozen assets and
training states. The [optimization validation](batch-optimization-validation.json)
contains all five ledgers, raw reports, final combined checks, preserved failures,
wrapper evidence and complete external validation-harness sources.
[First-five inference records](batch-optimization-validation.json) and the
[current scaling report](scaling.md) give per-setting results. Held-out model
quality and long-run convergence remain unmeasured.

The **Batch optimization 2** milestone is `3285b90`, following PR21 merge
`c26e927`. One further Astra Ultra context evaluated 5 candidates and selected 4 assembly/PTX commits after the first 5 contexts selected 17 of 25 candidates. Selected commits: [`694291b`](https://github.com/pagel-s/baremetalchat/commit/694291b41880caed2d30b437f69cce79514886fe), [`998f213`](https://github.com/pagel-s/baremetalchat/commit/998f2130cee2a766356b57e8bb386bf6065ca5e6), [`927acca`](https://github.com/pagel-s/baremetalchat/commit/927acca93787c3fc4233020d730f3fd9ca471185), [`3285b90`](https://github.com/pagel-s/baremetalchat/commit/3285b9052d0db86f0a3de656f44e80b7b9435277).
The 7 paired 41-update comparisons against `c26e927` measure 1.003–1.204× throughput and preserve all four native gradient/optimizer images byte for byte. Small differences remain subject to timing variability.
Fresh core comparisons have lower native medians in 5/5 sizes,
and the width-256 sweeps in 7/7 sequence and 9/9 batch settings.
The separate 4/512/S1024/B8 case takes 61.17 versus 58.28 ms,
a remaining 5.0% native latency gap. The additional-geometry table
also reports 8/256/S513/B16 and 16/512/S512/B8; native latency is lower in
0 of its 2 valid compiled comparisons. All earlier table values and
history series remain fixed. Available GPU memory affects large-batch throughput: eligible runs retain more forward activations, and the runtime recomputes them when caching is unavailable.
At `8/256/S513/B16`, the compiled PyTorch reference fails the unchanged gradient gate in fifteen tensors, so its timing is excluded. Native prechecks, the eager reference and the separate fully independent native training case pass; native and eager timings remain available.

Source `3285b90` passes 34 CPU tests, 17 fully independent training cases and 3 B3/A2/K3 production workflows through promotion, decode/replay and independent logits. The positive independent coverage now includes 4/1024/S2048/B2/K1 and
16/512/S2048/B1/K1, plus 16/512/S512/B8/K1. The inherited strict `8/256/S256/B8/A1/K3` failure remains recorded: four gradient and nine parameter elements exceed unchanged tolerances, with byte-identical native states and losses against the retained control. It is excluded from positive counts.

The four new complete native inference requests measure 0.978–1.014×
throughput against `c26e927`, with bit-identical outputs and passing short F32/
generation-BF16 references. Those incremental ratios have their own
[inference record](inference-comparison.json); the preceding 1.31–2.18× gains
and 0.96× short-request result remain attributed to `7eb16b2` above.
[Follow-up validation](batch-followup-validation.json) retains this context, final comparisons, compiler logs and the
preserved failed control. The original [first-five report](batch-optimization-validation.json)
remains unchanged. Held-out quality and long-run convergence remain unmeasured.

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

## GPT-2-scale extension

Source `31ce395` adds training measurements at 12 layers/width 768 (86.51M
parameters) and 30 layers/width 576 (121.95M), using batch one and contexts 128
and 1,024. The [report and figure](gpt2-scale.md) retain twelve timing records
of ninety samples each and eight passing independent one- and three-update
trajectories. Assembly/PTX measures 1.12–1.18× compiled PyTorch's throughput.
Original figures, earlier sample records and all previous history milestones
remain byte-identical. The report preserves the storage interruptions, compiler
crash and recovery proof that all ten completed timing records were unchanged.
