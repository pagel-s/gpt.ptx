# Training performance

The measurements compare complete F32 training updates on an NVIDIA RTX 4080
(16 GB), with TF32 disabled. Every retained record contains ninety samples:
three repetitions of ten warmup and thirty measured updates. Native and
reference processes run sequentially under one resource lock on CPUs 0–15.
Source identities, software versions, geometry and raw samples are recorded in
[final validation](final-four-validation.json).

Each refreshed metric is labeled **↓ Lower is better** for update time or
**↑ Higher is better** for throughput. Initial native overlays use matched
physical geometry and documented source data. Complete same-source series use
gray dashed lines; partial coverage uses unconnected markers. Missing
measurements remain absent. [Initial-comparison data](training-initial-comparison.json)
records the selected rows, coverage and provenance.

## Baseline and model size

![Baseline and optimized parameter scale](training-baseline.svg)

The figure contains all five original model sizes in Assembly/PTX, PyTorch eager
and PyTorch compiled, plus the optimized Assembly/PTX curve. Its
[original SVG](training-performance.svg), [JSON](training-performance.json) and
[CSV](training-performance.csv) are preserved. [Benchmark methods](benchmark.md)
define the workload and timing boundaries.

![Initial and optimized parameter comparison](training-comparison.svg)

The model-size comparison uses context 128 byte tokens, physical batch one and
accumulation one. All modes use matching initialization, token windows and
schedules, including Muon and AdamW updates.

Assembly/PTX has a lower median update time than compiled PyTorch in 5 of 5 matched settings; throughput ratios range from 1.10× to 2.36×.

[Core JSON](training-comparison.json) and [CSV](training-comparison.csv) retain
every measurement. Small differences between separate sweeps should be assessed
against the complete sample distributions.

## Sequence length

The 8-layer, width-256 model uses physical batch one and accumulation one at
S32, S64, S128, S256, S512, S1024 and S2048. The scaling harness supplies matching
windows from a fixed-seed 131,071-token corpus.

![Initial and optimized sequence comparison](training-sequence.svg)

Assembly/PTX has a lower median update time than compiled PyTorch in 7 of 7 matched settings; throughput ratios range from 1.29× to 1.67×.

## Physical batch and sequence length

Effective batch is `N=Bdev×A`; each update contains `S×Bdev×A` contributing
tokens. These comparisons use actual physical batch `Bdev=N`, accumulation
`A=1`, independent causal boundaries and the same mean token loss. The PyTorch
batch reference uses `torch.vmap`; compiled measurements apply
`torch.compile(fullgraph=True)` to the model and optimizer.

![Initial and optimized physical-batch comparison](training-batch.svg)

The batch sweep covers B1, B2, B4 and B8 at S128, S512 and S1024.

Assembly/PTX has a lower median update time than compiled PyTorch in 12 of 12 matched settings; throughput ratios range from 1.09× to 1.47×.

![Matched sequence and batch throughput ratios](training-sequence-batch.svg)

Both panels share one color scale. Each cell is native tokens/s divided by
compiled PyTorch tokens/s: **↑ Higher is better**, with **1× parity**. The pair
must have the same actual sequence length, physical batch, accumulation and
source/milestone. Blank cells mean no matched retained pair exists. Accumulation
measurements with `Bdev=1,A=N` do not supply physical-batch points.

## Width-512 cases

The 4-layer, width-512 model at S1024 and the 16-layer, width-512 model at S512
have separate B1/B2/B4/B8 sweeps, each with accumulation one.

![Initial and optimized width-512 comparison](training-width512-batch.svg)

Assembly/PTX has a lower median update time than compiled PyTorch in 8 of 8 matched settings; throughput ratios range from 1.02× to 1.23×.

The additional `8/256/S513/B16/A1` case has its own recorded geometry.
The final S513/B16 compiled reference fails its unchanged numerical gate; that mode is excluded from timing. Native and eager results remain in the linked scaling report.

[Scaling JSON](training-scaling.json) and [CSV](training-scaling.csv) contain
74 retained scaling records. Any excluded mode has its
original failed numerical report and carries no timing or speed ratio.

## GPT2 scale

[GPT2-scale measurements](gpt2-scale.md) cover 12/768 (86,508,434 parameters) and
30/576 (121,947,818 parameters), at S128 and S1024 with B1/A1. Their initial
comparison uses the separate GPT2 measurements and matching geometry.

Assembly/PTX has a lower median update time than compiled PyTorch in 4 of 4 matched settings; throughput ratios range from 1.12× to 1.22×.

## Optimization history plots

![Native training performance history](training-progress.svg)

The panels show native update time across model sizes and the largest original
model across recorded milestones. [Complete history data](training-progress.json),
[CSV](training-progress.csv) and [scaling history data](training-scaling-progress.json)
retain the measurements behind these plots. Baseline and final comparisons use
their recorded inputs and source identities.

## Numerical verification

Each retained benchmark mode passes its fresh independent loss/full-gradient
check. Its optimizer isolation check then uses recovered native gradients.
Separate strict trajectories compute their own forward pass, gradients,
parameters and optimizer state at every update from identical initialization.
On source `418b71f`, 40 of 46 independent F32 trajectories pass under the
original tolerances and six retain strict numerical discrepancies. The
[current comparison](training-optimization.md) reports the expanded audit.

The tolerances are `rtol=0.005, atol=4e-7` for gradients,
`rtol=0.005, atol=3e-6` for parameters and moments, and `atol=2e-5` for mean loss.
Full F32 trajectory failures remain recorded at those tolerances. Exact-prior
single-step checks and F64 diagnostics are reported with their own scope.
Compiler and storage interruptions are execution failures, separate from
completed numerical comparisons. [Final validation](final-four-validation.json)
contains the outcomes, complete tensor reports and reproduction helpers.

## Language training and held-out loss

The fixed 8/256/S128/B4/A1 byte-model experiment completes **24,832 updates** in
native code and **24,832 updates** in an independent PyTorch eager reference
from the same initialization. Final held-out test cross-entropy is **2.4791 nats/byte native** and
**2.4994 nats/byte eager**.

![Training and validation cross-entropy](language-convergence.svg)

The panels show 100-update mean training CE and held-out validation CE, both
**↓ Lower is better**. [JSON](language-convergence.json) and [CSV](language-convergence.csv)
record the disjoint data splits, fixed checkpoints, full horizon and one final
test evaluation per completed run. These losses describe this fixed byte-model
experiment.

The compiled long-horizon attempt failed an AOTAutograd assertion after
**11,487 updates**, before its final test. [The retained failed record](language-compiled-failure.json)
contains the full partial loss trace, exact error and helper provenance. The
quality figure uses the complete eager run. Compiled performance measurements
retain their separate short-run timing scope.

## Reproduction

[Benchmark methods](benchmark.md#reproduce) provide the normal batch-one command.
The `reproduction_helpers` field in [final validation](final-four-validation.json)
embeds the exact physical-batch comparator, independent trajectory oracle,
language-quality helpers and renderer used for this publication. Raw records
retain each helper's arguments, source identity and execution protocol.
