# Objective and acceptance

## Current objective

Finalize a reproducible LLM **training and inference loop whose model/data
computation runs in hand-written x86-64 assembly and PTX**. It must train from
real shards, save updated state, select a trained inference snapshot and generate
multiple tokens without Python deciding per-step or per-token transitions.

NASM, the linker, Linux syscalls and the NVIDIA driver are part of this stack.
The native CPU compiler prepares immutable model plans and initialization assets.
Python/NumPy independently check results and generate validation fixtures.
Framework execution, CUDA C/C++ kernels and BLAS libraries are absent from the
native model loop.

## Supported scope

The acceptance models are `native_byte_small` (4 layers, width 128, 32-byte
context) and `native_byte_medium` (6 layers, width 192, 64-byte context). Both
use a 256-token vocabulary, real token embeddings, an untied head and one GPU.
Token IDs are raw bytes.

An additional custom geometry (8 layers, width 256, 128-byte context,
6,684,906 parameters) passed native preparation, three-step training, promotion,
decode/replay, independent inference and derivative checks. Other compiler geometry limits
have CPU checks; they do not establish maximum-size GPU coverage.

The runtime retains parameters and optimizer state across K steps in one process.
The native launcher does not implement exact cross-process optimizer/schedule
resume. A saved data cursor records data progress only. Long-run convergence,
larger models, distributed training and leaderboard results are separate work.

## Acceptance criteria

1. Prepare each model without Python; run at least three real steps in one
   native process with finite cross-entropy and updated AdamW/Muon state.
2. Read real windows/targets across shard boundaries and stream wraps. Publish
   the saved cursor after the final successful optimizer/checkpoint completion.
3. Scatter WTE/value-embedding gradients by token ID. Unconsumed rows retain
   zero first moments; consumed IDs beyond the context-row range receive updates.
4. Produce model-matched receipts and exact-size optimizer images, then promote
   them into named inference snapshots without Python.
5. Generate four or more tokens through incremental decoding and native replay,
   with equivalent prompt semantics, finite logits and agreement within tolerance.
6. Recompute inference logits independently from the selected weights outside
   execution; inspect complete checkpoint state for finiteness. Independently
   check mean training CE and finite-difference gradient probes for every used
   parameter tensor in a fresh one-step run.
7. Trace preparation, tokenization, training, promotion and generation, and
   establish that Python is not launched in these stages. Require no virtual
   environment until optional independent checkers run afterward.

`bash build/verify_native_workflow.sh` verifies all three geometries. Run
`bash build/verify_native_backward.sh native_byte_small` and its
`native_byte_medium` counterpart for independent training CE/gradient checks.
The configured custom backward command is documented in `native_linux.md`.
These commands use isolated working copies and retain logs, traces and oracle
results. The NumPy checkers run after native execution has finished.

The complete workflow gate passed on 2026-11-11 on native Linux/RTX 4080 at native
compiler/frontend revision `589fc9c`, with both model sizes and the independent
post-run inference oracle. Both complete native pipelines ran without Python or
a visible `.venv`, including model preparation.
The independent F32 backward gates also passed for all three geometries: two full-tensor
directional derivatives plus one sampled coordinate per used tensor, 96 probes
for small, 138 for medium and 180 for custom, at 0.2% relative tolerance. This is not an exhaustive
scalar-gradient check or whole-model BF16 verification. A separate small-model
64-step run lowered loss by 31.53% on a tiny repeated-text corpus; language
quality remains outside this demonstration.

## Python boundary

`build/native_schedule` prepares immutable model plans, float assets and complete
optimizer schedules in CPU assembly. Python references and fixture generators
serve independent validation only. Native paths cover byte tokenization, shard
reading, cursor updates, manifest writing, full parameter initialization, optimization, promotion,
generation control and sampling. Shell launchers configure and invoke the
native programs.
