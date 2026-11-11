# Objective and acceptance

## Current objective

Finalize a reproducible LLM **training and inference loop whose model/data
computation runs in hand-written x86-64 assembly and PTX**. It must train from
real shards, save updated state, select a trained inference snapshot and generate
multiple tokens without Python deciding per-step or per-token transitions.

NASM, the linker, Linux syscalls and the NVIDIA driver are part of this stack.
Python/NumPy may prepare immutable schedules/test inputs before execution and
independently check results afterward. Framework execution, CUDA C/C++ kernels
and BLAS libraries are absent from the native model loop.

## Supported scope

The acceptance models are `native_byte_small` (4 layers, width 128, 32-byte
context) and `native_byte_medium` (6 layers, width 192, 64-byte context). Both
use a 256-token vocabulary, real token embeddings, an untied head and one GPU.
Token IDs are raw bytes; GPT-2/BPE preprocessing remains an optional diagnostic.

The runtime retains parameters and optimizer state across K steps in one process.
The native launcher does not implement exact cross-process optimizer/schedule
resume. A saved data cursor records data progress only. Long-run convergence,
larger models, distributed training and leaderboard results are separate work.

## Acceptance criteria

1. Prepare each model once; run at least three real steps in one native process
   with finite cross-entropy and updated AdamW/Muon state.
2. Read real windows/targets across shard boundaries and stream wraps. Publish
   the saved cursor after the final successful optimizer/checkpoint completion.
3. Scatter WTE/value-embedding gradients by token ID. Unconsumed rows retain
   zero first moments; consumed IDs beyond the context-row range receive updates.
4. Produce model-matched receipts and exact-size optimizer images, then promote
   them into named inference snapshots without Python.
5. Generate four or more tokens through incremental decoding and native replay,
   with equivalent prompt semantics, finite logits and agreement within tolerance.
6. Recompute inference logits independently from the selected weights outside
   execution; inspect full small-model checkpoint state for finiteness.
7. Trace training, promotion and generation execution and establish that Python
   is not launched in those runtime stages.

`bash build/verify_native_workflow.sh` is the real-GPU verification command.
It uses an isolated working copy and retains logs, traces and oracle results.
A successful workflow run establishes these acceptance criteria.

The gate passed on 2026-11-11 on native Linux/RTX 4080 at runtime revision
`025d589`, with both model sizes and the independent post-run inference oracle.
This records workflow/inference evidence; whole-network derivative checking is
tracked separately.

## Python boundary

Remaining offline Python: schedule/topology/fixture generation, microbatch
preparation, optional GPT-2 tokenization and independent checkers. Native paths
cover byte tokenization, shard reading, cursor updates, manifest writing, full
parameter initialization, optimization, promotion, generation control and sampling.
Shell launchers configure and invoke the native programs.

## Historical benchmark work

The d24/nanochat speedrun campaign and corrected throughput measurements remain
in `training_roadmap.md`, `OPEN_TASKS.md` and `SCOREBOARD.md`. Those chronological
research logs contain superseded plans. Beating nanochat on 8×H100 is not a
completion requirement for this native workflow. Subsystem parity does not
establish a benchmark victory or a full train-to-quality result.
