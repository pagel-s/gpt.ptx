# Objective

baremetalchat provides a reproducible language-model training and inference
loop in hand-written **x86-64 assembly and PTX**: prepare a model, train from
token shards, recover complete training state, evaluate held-out text and
generate bytes.

NASM, the linker, Linux syscalls and the NVIDIA driver form the execution stack.
CPU assembly prepares model plans, initialization assets and optimizer schedules;
Bash orchestrates builds and launchers.

## Scope

Training uses one GPU, 256 byte tokens, real token embeddings, an untied head,
Muon and AdamW. AdamW uses epsilon `1e-10`. Physical batches process independent
sequences simultaneously; accumulation averages multiple batches before an
update. Model dimensions, context, batch and accumulation are build-time choices.

The `small` and `medium` presets are 4 layers/width 128/context 32 and 6/192/64.
Explicit dimensions support larger models; the benchmark suite spans up to
121.95M parameters and sequence lengths through 2,048 bytes. The
[workflow](workflow.md) lists configuration bounds, memory considerations and
commands. [Numerical results](final-four-validation.json) identify tested cases
and their outcomes.

## Implemented and verified

| Area | Behavior and evidence |
| --- | --- |
| Training | Mean token-loss objective, repeated-ID embedding gradients, AdamW/Muon updates, sequential shards and stream wrap |
| Recovery | Atomic complete-state bundles; exact uninterrupted/resumed equality across three configurations, with corruption and interruption checks |
| Evaluation | Every next-byte target scored once, including partial context windows; thirteen float64 comparisons and twenty-four rejection cases pass |
| Inference | Protected named snapshots, incremental KV decode, sliding replay and optional sampling; training state is preserved |
| CPU checks | All 34 pass; [verification evidence](final-source-preflight.json) |
| Independent F32 trajectories | 46-case audit: 40 of 46 final-source independent F32 trajectory checks pass under the original tolerances. 6 retain strict numerical discrepancies. |
| Performance | Matched eager/compiled F32 PyTorch comparisons, TF32 off, 90 samples per point; Assembly/PTX has a lower median update time than compiled PyTorch in 5 of 5 matched settings; throughput ratios range from 1.10× to 2.36×. Assembly/PTX has a lower median update time than compiled PyTorch in 4 of 4 matched settings; throughput ratios range from 1.12× to 1.22×. |
| Held-out learning | Both native and eager PyTorch complete 24,832 updates; final validation/test CE is 2.0528/2.4791 for native and 2.0852/2.4994 for eager |

[Recovery and evaluation evidence](recovery-evaluation-validation.json),
[complete numerical results](final-four-validation.json) and
[learning evidence](language-convergence.json) retain the raw outcomes and
protocols. The [README](../README.md) presents performance figures with their
original, current and history data links.

## Validation scope and limitations

Independent checks cover formulas, losses, gradients, parameters and optimizer
moments. Strict F32 trajectory failures retain their original thresholds and
coordinates. Reduction order changes rounding, and adaptive updates can amplify
small gradient differences. Float64 checks from the same prior state isolate
local arithmetic; held-out experiments measure the resulting learning behavior.
Complete tensors are compared with independent references; finite-difference
checks use sampled coordinates and directions. Training verification uses F32.
Whole-model BF16 training and exhaustive finite-difference coverage are unverified.

The learning comparison uses one 6.68M-parameter model, Tiny Shakespeare and
seed 42, with disjoint splits, fixed initialization and schedule, predeclared
validation points and one final test evaluation. Native validation CE reaches
1.5446 at update 12,416 and rises to 2.0528 by update 24,832, showing late
overfitting. The quality evidence is limited to this byte-language experiment;
general assistant and instruction-following quality are unmeasured.

The compiled quality run stops at update 11,487 with an internal AOT Tensor
invariant error. Its [partial trace and error](language-compiled-failure.json)
remain part of the results. The complete learning comparison uses PyTorch eager;
short-run performance figures include both reference modes when their numerical
gates pass.
