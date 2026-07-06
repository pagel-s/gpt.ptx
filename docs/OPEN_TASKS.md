# Open Tasks

Snapshot of remaining work on branch `tensor-core-forward-and-resident-adamw`
(base `main` = 5fd723f). Everything below the "Done" line is verified + pushed.

## Done + verified (this branch)
- **#18** — full training forward **and** backward on bf16 tensor cores (Q/K/V,
  attn-output, MLP fc/proj, both gradient directions) via `D24_FRONTIER_BF16`,
  gated on `forward_projection_frontier_mode` so base mode stays bit-exact.
  Backward wmma kernels (`matmul_transb_mma_backward_a/b`, `ptx/mma_backward.cu`)
  verified standalone. LM-head backward stays scalar (N=vocab not %16).
- **#14 Phase 1** — resident AdamW (`ADAMW_RESIDENT_STEPS`), byte-identical to K
  sequential file-carried steps.
- **#14 Phase 2** — Muon multi-step carry (`MUON_CARRIED_CHECKPOINT_BIN` +
  `D24_MUON_STEP`) and resident Muon (`MUON_RESIDENT_STEPS`), both byte-identical
  verified on maddog (K=2 and K=3). Harnesses: `build/build_test_d24_adamw_resident.sh`,
  `build/build_test_d24_muon_resident.sh`.
- **depth-24 `world_size=8` unblocked** — rank-distinguished gradient image names
  (`build_microstep_path` writes `microstep_<m>_rank_<r>`) + speedrun uses
  `real_gradient_contributions=True`. Full speedrun runtime+reduction+optimizers
  run on maddog (48GB).
- **Phase 3 S1** — in-runtime gradient reduction (`D24_INRUNTIME_REDUCE`, commit
  dafb6fb): runtime accumulates the reduced gradient on-device over its 32
  microstep×rank passes and emits `d24_frontier_reduced_parameter_grads_f32.bin`
  directly, dropping the reducer process + 32×494MB image writes. Verified vs the
  file reducer.
- **Phase 3 S2** — combined resident optimizer (`build/build_test_d24_combined_optimizer.sh`):
  ONE binary runs the resident AdamW phase then the resident Muon phase in one
  process. Kept as two separate `.o` files linked together (the only global in
  each is `_start`), gated by `-DCOMBINED_OPTIMIZER` so standalone builds are
  unchanged: AdamW keeps `_start` and, after destroying its CUDA context on the
  success path, `jmp`s to `muon_optimizer_entry` (Muon's renamed entry) instead
  of exiting — jmp-chaining sidesteps the unbalanced `PUSH_ARG` stack, and
  freeing AdamW's context first keeps peak GPU use at max(phase) ~11GB not the
  sum. Both checkpoints byte-identical to standalone `ADAMW_RESIDENT_STEPS=K` /
  `MUON_RESIDENT_STEPS=K` (K=2), verified on maddog.

## Open — Phase 3 (merge): fuse the pipeline into one resident process
Goal: one process holds params + optimizer state on the GPU across K steps with
no disk between stages (checkpoint every K). S1 + S2 done. S3 Slice 1 (Muon
on-device handoff, isolated) and Slice 2 (real runtime->Muon single process) are
done + verified on maddog; the disk round-trip between backward and the Muon
optimizer is eliminated. Slice 3b (both optimizers fused into the runtime:
fwd->bwd->reduce->AdamW->Muon in one process) is also done + verified. Remaining
S3 work: Slice 3a — the K-step resident loop (below).

### S3 — full single-process fusion
Fuse the optimizers into the RUNTIME process so one process does, per step:
forward → backward → in-runtime reduce (S1) → resident AdamW update → resident
Muon update, with params + optimizer state resident on the GPU across K steps and
no disk between stages. VERIFY: the K-step result matches the staged file pipeline
(byte/tolerance). Largest build in the campaign — land verified sub-slices.

**Scope findings (2026-07-06):** unlike S2 (independent phases, separate
contexts, disk-carried inputs), S3 needs a SHARED CUDA context + on-device
gradient-pointer handoff — no disk between reduce and the optimizer.
- **Muon is the clean first handoff.** The runtime's S1 emits
  `d24_frontier_reduced_parameter_grads` and Muon consumes that SAME layout
  (`test_d24_muon_gate_optimizer.asm:117`). Muon streams each matrix-row
  gradient slice to device slot 8 via a per-row disk seek (PLAN_GRADIENT_OFFSET)
  + `htod` (~L686-707, and the resident per-step stream). Fusion = skip that
  disk-read and point the gradient devptr at `runtime_reduced_devptr + offset`.
- **AdamW is harder** — it consumes `d24_adamw_reduced_parameter_grads` (its own
  param order, `test_d24_adamw_optimizer.asm:211`), a DIFFERENT layout from the
  runtime's frontier-reduced. Needs an on-device re-layout (frontier→adamw)
  before the AdamW update. Defer to a later slice.
- **Mechanism (reuse the .o's, jmp-chain like S2):** runtime (under a new
  `-DFUSE_MUON`) keeps its context alive (skip `cuda_ctx_destroy` ~L15196),
  stores the S1 reduced-grad devptr in a shared global, and `jmp`s to a Muon
  fused-entry instead of exiting. Muon (under the same flag) skips
  `cuda_init`/module-load (reuse the runtime's context + module — kernels.ptx
  already holds the Muon kernels), reads its matrix-slice grads from the shared
  devptr instead of disk, runs the resident update, writes the checkpoint.
- **Slice 1 — DONE + verified on maddog (K=2).** `build/build_test_d24_fuse_muon.sh`
  + `tests/test_d24_fuse_muon_driver.asm`. Under `-DFUSE_MUON` the resident matrix
  loop device-copies each gradient slice from `fuse_grad_devptr` (`cuMemcpyDtoD`,
  new `cuda.asm` wrapper) instead of pread+htod, and `muon_fused_entry` reuses a
  caller-provided `fuse_ctx`/`fuse_module` instead of `cuda_init`'ing its own. The
  driver isolates the handoff from the runtime by fulfilling the same contract
  (make ctx+module, upload the disk frontier-reduced grad to a resident buffer,
  `jmp muon_fused_entry`). Fused checkpoint byte-identical to standalone resident
  Muon. Note: the driver streams the ~2.9GB upload in 256MiB chunks (NASM `resb`
  overflows >2GB); the on-device gradient buffer must be sized to the plan's max
  grad offset (== the frontier-reduced file size, ~2.9GB), or the DtoD bounds
  check rejects it (this is what caught the stale 494MB local image).
- **Slice 2 — DONE + verified on maddog (K=2).** `build/build_test_d24_fuse_runtime_muon.sh`.
  One binary does forward -> backward -> in-runtime reduce (S1) -> resident Muon in
  a single process; the reduced gradient is handed to Muon ON-DEVICE (no disk
  round-trip between backward and the optimizer). Under `-DFUSE_MUON` the runtime
  keeps `d_reduced`/`cu_ctx`/`cu_module` alive past the reduce finalize
  (`test_d24_runtime_plan_skeleton.asm` ~L15086, before `FREE_DEVICE_PTR
  d_reduced`), stores them into `fuse_ctx`/`fuse_module`/`fuse_grad_devptr`, and
  `jmp`s to `muon_fused_entry`. Runtime build gained a `FUSE_MUON_BUILD` .o-only
  mode (reuses manifests, skips schedule regen). The runtime still emits
  `d24_frontier_reduced` so the standalone golden can read it; fused-runtime Muon
  checkpoint byte-identical to standalone resident Muon over that gradient.
- **Slice 3b — DONE + verified on maddog (K=2).** BOTH optimizers fused into the
  runtime: fwd -> bwd -> reduce -> resident AdamW -> resident Muon, one context.
  - **3b-i** (`build/build_test_d24_fuse_adamw.sh`): on-device AdamW gradient.
    Under `-DFUSE_ADAMW` the resident AdamW assembles its reduced gradient into a
    resident device buffer (`d_adamw_grad`, ZEROED after alloc so hole regions
    match the fresh/ftruncated disk file — a cuMemAlloc-isn't-zeroed gotcha) and
    the K-step loop reads each chunk's grad slice via `cuMemcpyDtoD` (no
    `d24_adamw_reduced` disk round-trip). Byte-identical to disk-fed resident.
  - **3b-ii** (`build/build_test_d24_fuse_runtime_full.sh`): the runtime chains
    AdamW then Muon. `-DFUSE_ADAMW_CHAIN` makes AdamW's entry `adamw_fused_entry`
    (reuses `fuse_ctx`/`fuse_module`, no create/destroy) and its exit `jmp`
    `muon_fused_entry`; the runtime (`-DFUSE_MUON -DFUSE_ADAMW`) routes its
    post-reduce handoff to `adamw_fused_entry`. Three `.o`s linked (only global
    `_start` is the runtime's). Both checkpoints byte-identical to standalone
    residents. NOTE: fused AdamW still consumes its COMPILE-TIME incbin'd grad
    (same as standalone) — proves the plumbing; fresh per-step AdamW grads are a
    3a concern. Added `cuda_memcpy_dtod` to asm/cuda.asm+cuda.inc.

- **Slice 3a (remaining) — the K-step resident loop.** Feed updated params back
  into the forward and stay resident across K steps (currently one fused step per
  process); checkpoint every K. Biggest architectural change — the runtime is
  single-pass today. Also needs the runtime to hand AdamW its FRESH per-step
  gradients on-device (an "S1 for AdamW": accumulate the 4 AdamW grad components
  — x0/transition/value-stream/lm-head — on-device in the adamw-chunk layout,
  replacing AdamW's compile-time incbin'd sources), since the loop recomputes
  grads each step. Muon already gets fresh grads (d_reduced).

## Environment (maddog2020 — required for depth-24 verification)
16GB WSL2 can't hold the ~11GB resident state; use maddog (6× ~48GB GPUs, idle).
- `ssh sebastian@maddog2020.chem.gla.ac.uk` (key-based). `CUDA_VISIBLE_DEVICES=0`.
- nasm not on PATH: `export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH` (built
  from source, no sudo).
- Clone: `/mnt/STORAGE7/sebastian/minimalgpt_tc` (this branch); `git pull`.
- `.venv` is numpy-only (no torch) → build with `D24_SKIP_REFERENCE_CHECKS=1`.
- depth-24 speedrun data is generated there; reuse with `D24_REUSE_D24_GRADIENTS=1`
  (full regen: `BENCHMARK_PREFIX=nanochat_d24_speedrun bash build/build_test_d24_muon_gate_optimizer.sh`, ~15min).
- Long runs: launch with `nohup ... &` and poll (a maddog-side `sleep` inside the
  ssh call; keep each ssh call short). Commit+push verified work promptly — the
  API session limit recurs.

## Minor follow-ons (non-blocking)
- LM-head backward matmul stays scalar (N=padded_vocab not a multiple of 16); the
  layer matmuls are the throughput-relevant ones and are already bf16.
- #12 leftover audit: ~9 backward workspace buffers leak per microstep (MBs;
  audit before very large B / seq1024 B>4).
