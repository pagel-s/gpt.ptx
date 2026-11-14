# Objective

gpt.ptx provides a reproducible language-model training and inference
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
commands. [Numerical results](training-optimization.json) identify tested cases
and their outcomes.

## Implemented and verified

| Area | Behavior and evidence |
| --- | --- |
| Training | Mean token-loss objective, repeated-ID embedding gradients, AdamW/Muon updates, sequential shards and stream wrap |
| Recovery | Atomic complete-state bundles; exact uninterrupted/resumed equality across three configurations, with corruption and interruption checks |
| Evaluation | Every next-byte target scored once, including partial context windows; thirteen float64 comparisons and twenty-four rejection cases pass |
| Inference | Protected named snapshots, incremental KV decode, sliding replay and optional sampling; training state is preserved |
| CPU checks | All 34 pass; [verification results](training-optimization.json) |
| Independent F32 trajectories | 49 strict passes and 10 exact baseline discrepancies across 59 cases |
| Performance | [Current scaling sweep](training-current.json), 90 samples per geometry; [paired optimization results](training-optimization.md) reach 2.05× on the 121.95M model at S1024/B4/A1 |
| Held-out learning | Current gpt.ptx and the recorded eager reference each complete 24,832 updates; final validation/test CE is 2.0528/2.4791 for gpt.ptx and 2.0852/2.4994 for eager |

[Recovery and evaluation evidence](recovery-evaluation-validation.json),
[earlier full-tensor audit](final-four-validation.json) and
[current learning evidence](language-current.json) retain the outcomes and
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
