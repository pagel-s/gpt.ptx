# Objective

Deliver a reproducible LLM training and inference loop in hand-written
**x86-64 assembly and PTX**: prepare a model, train from real token shards,
preserve inference weights and generate multiple tokens.

NASM, the linker, Linux syscalls and the NVIDIA driver form the execution stack.
The CPU assembly compiler prepares model plans, initialization assets and
optimizer schedules. Bash scripts orchestrate builds, training, promotion and
generation. Independent numerical references check the results.

## Current scope

The verified models are `small` (4 layers, width 128, context 32), `medium`
(6/192/64) and `custom` (8/256/128). They use one GPU, 256 byte tokens, real token
embeddings, an untied head, Muon and AdamW. The compiler accepts additional
geometries within the bounds documented in the [workflow](workflow.md).
Configurable device batches process independent sequences simultaneously;
accumulation averages several device batches before each update. Model size,
context length, device batch and accumulation are
build-time choices. The [larger-model training checks](gpt2-scale.md) extend coverage through 121.95M
parameters at contexts 128 and 1,024. Sequence sweeps cover lengths through 2,048
byte tokens.

Training keeps parameters and optimizer state across all steps in one process.
Successful invocations publish an atomic, SHA-256-validated training bundle.
`--resume` restores the complete optimizer, schedule position and data cursor in
a fresh process. Named promotions preserve inference weights. Held-out evaluation
scores finite token streams with the assembly/PTX forward runtime, including
partial context windows.

## Acceptance criteria

1. Prepare each model and run at least three real optimizer steps with finite
   cross-entropy and updated AdamW/Muon state.
2. Read windows and next-token targets across shard boundaries and stream wraps.
   Publish the saved cursor after final optimizer/checkpoint completion.
3. Scatter WTE and value-embedding gradients by token ID. Repeated IDs accumulate;
   untouched rows retain zero first moments.
4. Produce model-matched receipts and exact-size optimizer images, then promote
   them into protected, named inference snapshots.
5. Generate at least four tokens through incremental decoding and replay, with
   equivalent prompt semantics, finite logits and agreement within tolerance.
6. Independently recompute inference logits and mean training cross-entropy,
   inspect complete checkpoint state and probe gradients for every used tensor.
7. Verify the execution stack through process traces and retain test reports.
8. Compare completed training steps across model sizes, sequence lengths and
   effective batches against F32 PyTorch, with isolated measurements, explicit
   device-batch/accumulation labels and retained raw samples.
9. Recover complete training state across processes with exact uninterrupted-run
   equality, reject corrupt or incompatible bundles, and preserve the previous
   complete bundle through interrupted publication.
10. Score disjoint validation/test streams with exact target coverage, independent
    loss checks and preserved training state; measure convergence on real text.

`bash build/verify_workflow.sh` exercises all three configurations in isolated
working copies. `build/verify_backward.sh` checks fresh one-step training runs.
The [workflow guide](workflow.md#recorded-verification) records commands,
tolerances and results.

## Verified results

The [hardening report](hardening.md) records runtime failure handling, checkpoint
publication, inference and geometry checks. It distinguishes compiler bounds,
initial-update passes and strict multi-update numerical limits.

The complete workflows passed on Linux/RTX 4080 on 2026-11-11. All three
configurations completed preparation, three real optimizer steps, checkpoint
promotion, decode/replay and independent inference checks.

Current source `3285b90` completes the one-context follow-up to `c26e927`.
One further Astra Ultra context evaluated 5 candidates and selected 4 assembly/PTX commits after the first 5 contexts selected 17 of 25 candidates.
Source `3285b90` passes 34 CPU tests, 17 fully independent training cases and 3 B3/A2/K3 production workflows through promotion, decode/replay and independent logits. Seven K41 native pairs preserve complete states. Fresh training
comparisons cover five core sizes and 19 scaling geometries; four
incremental inference comparisons preserve all token/logit bits and pass short
F32/generation-BF16 references. The inherited strict `8/256/S256/B8/A1/K3` failure remains recorded: four gradient and nine parameter elements exceed unchanged tolerances, with byte-identical native states and losses against the retained control. It is excluded from positive counts.
The training publication retains 71 valid timing records
(15 core and 56 scaling), each with ninety samples. At `8/256/S513/B16`, the compiled PyTorch reference fails the unchanged gradient gate in fifteen tensors, so its timing is excluded. Native prechecks, the eager reference and the separate fully independent native training case pass; native and eager timings remain available.
[Follow-up validation](batch-followup-validation.json) records this round; the [scaling report](scaling.md) gives measured
gains, regressions or near-neutral results with their timing boundaries.
Compiler bounds remain broader than the verified configurations.

At the first-five milestone, source `7eb16b2` passed 34 CPU tests, fourteen fully independent
training checks and three B3/A2/K3 production workflows through promotion and
both inference modes. Seven paired 41-update comparisons retain exact native
gradient and optimizer images. Fresh comparisons cover five model sizes and
seventeen sequence/device-batch geometries, with ninety training samples per
implementation and point. Four initial-weight inference configurations retain
one warmup and five alternating measured requests per revision, with identical
tokens and logits plus independent F32/generation-BF16 checks.

One inherited strict three-update failure at `8/256/S256/B8/A1/K3` remains
recorded with unchanged tolerances and byte-identical native control states.
[Optimization validation](batch-optimization-validation.json) retains the five
completed five-candidate contexts, selected and rejected changes, final numerical
checks and remaining limits. The [scaling report](scaling.md) gives the current
performance results and timing scope. Numerical/workflow verification and
held-out language quality are separate acceptance areas.

At the device-batching feature milestone, source `bee6122` passed 34 CPU tests, 77 compact-attention component
checks and nine fully independent training comparisons, including device batches
through 64 and sequence lengths through 2,048. Three production workflows pass
at device batch three and accumulation two, including promotion, both inference
modes and independent logits. [Batching validation](batching-validation.json)
retains the complete reports. Fresh sequence and device-batch comparisons retain
ninety samples per point and implementation.

At the preceding accumulation milestone, source `37387ef` passed 32 CPU tests, all three production
workflows at accumulation eight, five independent one-update comparisons and
eight independent three-update trajectories. Fresh model-size, sequence and
effective-batch comparisons retain ninety samples per implementation and point.
The [scaling report](scaling.md) identifies measured wins, remaining performance
costs and strict numerical limits.

F32 backward checks passed 96 probes for small, 138 for medium and 180 for custom
at 0.2% relative tolerance. Each used tensor receives two full-array directional
derivatives and one sampled coordinate. Whole-model BF16 verification and
exhaustive scalar-gradient coverage remain outside this test scope.

A separate 64-step small-model run reduced loss by 31.53% on a tiny repeated-text
corpus. This establishes fitting that corpus; language-quality evaluation is
future work.
