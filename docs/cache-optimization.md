# Activation cache optimization

Source `5a03a83` adds two assembly changes to the F32 training cache.
The first retains six attention slices when seven exceed the 3 GiB cache
budget, reconstructing the normalized input for backward. The second lets
the existing forward kernels write their activation cache views directly.

Each comparison runs 41 updates per invocation, discards ten warmup updates
and retains three repetitions of thirty measured update times per revision.
The exclusive hardware lock covers builds, validation and timing, with CPUs
0–15 and one CPU/compiler thread. All four complete gradient and optimizer
images match across revisions, warm runs and measured repetitions.

| Change | Layers / width | Context | Device batch | Before (ms) | After (ms) |
|---|---:|---:|---:|---:|---:|
| Six attention slices | 16 / 512 | 512 | 8 | 119.51 | 111.63 |
| Direct activation writes | 4 / 512 | 1,024 | 8 | 61.25 | 59.29 |
| Direct activation writes | 16 / 512 | 512 | 8 | 111.78 | 108.16 |
| Direct activation writes | 8 / 256 | 512 | 8 | 19.93 | 19.50 |
| Direct activation writes | 8 / 256 | 128 | 4 | 8.04 | 8.01 |
| Direct activation writes | 12 / 768 | 1,024 | 1 | 100.56 | 99.93 |
| Direct activation writes | 30 / 576 | 1,024 | 1 | 145.48 | 144.80 |

The second comparison starts from the first change. Independent paired
measurements have their own control samples. Small gains remain subject to
timing variability. These measurements compare native revisions; the matched
PyTorch figures retain their recorded source until the next complete sweep.

The first change passes ten component cases and seven exact-state training
pairs. The second passes sixteen component cases, four independent training
controls and eight exact-state training pairs, including an odd sequence
length and both larger models. Component checks cover cache contents,
high-precision numerical samples, poisoned outputs, guards and input preservation.

The inherited strict `16/512/S511/B8/K1` reference mismatch remains recorded
with identical native states. A whole-training BF16 check fails before timing
on both revisions; the executables and error logs are identical. Whole-model
BF16 training remains outside the verified F32 scope.

[Complete validation](cache-optimization-validation.json) preserves all paired
samples, component and independent training reports, source identities,
selected candidates and failure attribution. Historical figures and samples
remain at their recorded revisions.

Source `360e8b0` extends direct writes to Q/K/V, rotary outputs and the attention
output. Its separate-output rotary kernel preserves the original arithmetic;
the original 262 PTX entry bodies remain identical. The paired 4/512/S1024/B8
update falls from 59.22 to 58.45 ms, and 16/512/S512/B8 from 107.99 to 107.47 ms.

[Attention cache validation](attention-cache-validation.json) retains twenty
pipeline component cases, eight explicit alias cases, four independent training
controls and nine exact-state K41 pairs. The additional pair exercises a cache
that retains attention output while recomputing Q/K/V. The source audit records
the scratch and original-rotary paths used after denied optional allocation.

Source `6538596` applies the ReLU-squared derivative in the retained-input
MLP gradient kernel's final stores. Ordinary and compensated entries retain
their original ordered dot loops and the derivative's multiplication order.
The existing cache and tile selection determine eligibility.

| Layers / width | Context | Device batch | Accumulation | Before (ms) | After (ms) |
|---|---:|---:|---:|---:|---:|
| 4 / 512 | 1,024 | 8 | 1 | 58.56 | 57.87 |
| 16 / 512 | 512 | 8 | 1 | 107.57 | 105.76 |
| 6 / 960 | 65 | 1 | 3 | 93.62 | 92.39 |

The quality-experiment geometry, 8/256/S128/B4, measures 7.97 to 8.01 ms;
its third candidate repetition slows to 8.78 ms. This timing is inconclusive,
and all samples remain in the record. The 4/1024/S129/B1 control is effectively
flat at 59.76 to 59.79 ms. These pairs compare assembly/PTX revisions.

[Cached derivative validation](cached-derivative-validation.json) retains
56 component cases, six independent training controls and five exact-state
41-update pairs. An initial component harness run races output initialization
against a nonblocking stream; the unchanged production source passes after
an explicit initialization barrier. Both the failed run and corrected harness
results are preserved. Broader final-source checks and matched PyTorch
measurements remain pending.

Source `85574f7` also produces the cached FC preactivation and ReLU-squared
activation together in the existing large-tile projection kernel. Its ordinary
and compensated entries retain their original dot loops. The measured 4/512
and 16/512 targets change from 59.32 to 58.80 ms and 108.51 to 108.17 ms;
other tested configurations are effectively flat or mixed.

[FC activation validation](cached-fc-validation.json) preserves 48 component
cases and nine exact-state 41-update pairs. Five independent training controls
pass. One default-model F32 parameter comparison fails identically on the
unchanged control, with all four native images matching the candidate.

The original short-run timing shows a 2.52% slowdown. A predeclared follow-up
moves state compression until after both timing loops: the identical-source
control differs by 0.11%, and the candidate comparison by −0.23%. The original
slowdown remains recorded; these checks establish no causal explanation for it.
All source, sample and failure records remain available.
