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

## Open — Phase 3 (merge): fuse the pipeline into one resident process
Goal: one process holds params + optimizer state on the GPU across K steps with
no disk between stages (checkpoint every K). S1 done; S2 and S3 remain. These are
large multi-file ASM fusions — verify each on maddog before committing.

### S2 — combined resident optimizer
One process/binary holding BOTH resident optimizers (AdamW + Muon) on the GPU and
applying both across K steps, checkpointing both once. Param sets are DISJOINT
(AdamW = embeddings/head/scalars; Muon = matrices). Prefer a NEW
`tests/test_d24_combined_optimizer.asm` + `build/build_test_d24_combined_optimizer.sh`
that reuses both existing resident code paths (keep the standalone tests intact):
one shared CUDA context/module, register both kernel sets, run the AdamW resident
block then the Muon resident block. Resident blocks to reuse:
`test_d24_adamw_optimizer.asm` `.resident_run` (~L1190); `test_d24_muon_gate_optimizer.asm`
`.muon_resident_run` (~L1038, drives the matrix plan only — see the note there).
VERIFY: its AdamW checkpoint byte-identical to standalone `ADAMW_RESIDENT_STEPS=K`
AND its Muon checkpoint byte-identical to standalone `MUON_RESIDENT_STEPS=K`
(same K, reduced grads, schedule).

### S3 — full single-process fusion
Fuse the optimizers into the RUNTIME process so one process does, per step:
forward → backward → in-runtime reduce (S1) → resident AdamW update → resident
Muon update, with params + optimizer state resident on the GPU across K steps and
no disk between stages. VERIFY: the K-step result matches the staged file pipeline
(byte/tolerance). Largest build in the campaign — land verified sub-slices if a
single pass is too big.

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
