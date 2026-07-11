# Open Tasks

> ## THE REAL BOTTLENECK, resolved 2026-07-10: the GPU is STARVED, not slow
>
> After the value-embed gather removed 510k DtoH copies/step (db67429), a fresh nsys
> of the FUSED binary (`tools/maddog/nsys_fused_step.sh`, K=3) shows the step is now
> **launch-bound / host-bound**, not kernel-bound:
>
> | | K=3 | per step |
> |---|---|---|
> | GPU span | 145.01s | |
> | GPU busy | 96.45s (66.5%) | ~32s |
> | GPU idle | 48.56s | ~16s |
> | ...idle blocked in a CUDA API | 5.15s | ~1.7s |
> | ...idle **outside any CUDA API** (pure host) | **43.42s** | **~14.5s** |
> | `cuLaunchKernel` calls | 721,212 | **~240,000** |
> | `cuMemcpyDtoH` calls (was 1.53M) | 1,752 | ~580 |
>
> **~14.5s/step is the host feeding the GPU 240,000 tiny launches.** Kernel launches
> by count per step:
>
> | kernel | launches/step | share | GPU s (K=3) |
> |---|---|---|---|
> | **`f32_to_bf16`** | **92,257** | **38%** | 7.39 |
> | `matmul_transb_mma_tiled` | 31,552 | 13% | 14.46 |
> | `rmsnorm_f32` | 15,395 | 6% | 0.59 |
> | `residual_add` | 14,243 | 6% | 0.93 |
> | `rotary_qk_rmsnorm_f32` | 12,291 | 5% | 0.92 |
> | `accum_add_div_f32` | 8,382 | 3% | 1.08 |
> | `scalar_mul` | 7,077 | 3% | 0.49 |
> | `attention_value_f32_tiled` | 6,912 | 3% | 13.87 |
> | `softmax` | 5,377 | 2% | 8.65 |
>
> **This is the pivot: stop making individual kernels faster, start cutting launch
> count.** Every second of GPU saved was buying ~0.3s of wall (measured on
> `attention_scores_mma`) precisely because the wall is host-launch-bound.
>
> ### #1 — resident bf16 weight mirror (removes the weight half of f32_to_bf16, bit-exact)
> **WEIGHT MIRROR COMPLETE (forward + backward, all families).**
> Slice 1 (827acae) forward Q/K/V proj; slice 2 (2691bc3) forward attn-out + MLP
> fc/proj; slice 3 (backward, 2 commits) backward mlp-proj/fc/attn-out + Q/K/V all
> REUSE the forward mirror slots (same weight, same generation, before the optimizer)
> so backward adds zero memory. Every weight->bf16 conversion is now once per step,
> reused across all passes -- removes the WEIGHT half of the 92k/step f32_to_bf16
> (~46k). Forward slices are SEQ512_VERIFIED byte-identical; the whole mirror passes
> seq768 deep checker (train_ce 911.827393) + base exact (68.989494); fits seq2048 K=3.
> Backward slices verified locally at seq768 (maddog down); seq512 byte-identity for
> the backward + the clean fused launch-count measurement are PENDING maddog.
>
> **ACTIVATION CONVERSIONS — forward done (local campaign, maddog down).** Approach A
> (in-kernel conversion) validated + verified: matmul_transb_mma_tiled_f32a loads the
> activation as f32 and converts to bf16 in smem staging (RTNE idiom, byte-identical).
> ALL forward matmul activation conversions eliminated (proj + attn-out + MLP fc/proj).
> seq768 launch counter: 6,751 (weight mirror) -> 6,474. Remaining conversions:
> attention_scores Q/K and the backward grads (task #5, same pattern). A local
> cuLaunchKernel counter (cuda_report_launches) now measures every change at seq768; the
> seq2048 count + wall-time wait for maddog.
>
> Dead-end recorded: ln1-dedup (reuse Q's ln1 bf16 for K/V) broke the backward
> (transition-scalar grad max_error=140) with the forward CE unchanged -- do NOT
> skip/reuse activations; in-kernel f32a reorders nothing and is correct.
>
> Superseded next-lever note: The weights
> are done; the remaining conversions are activations (change every pass). Kill the
> launch either by (A) an in-kernel-converting matmul (f32 activation -> bf16 in smem
> staging; surgical, keeps f32 storage) or (B) bf16-native producing kernels ("store
> bf16 by default"). Recommend (A) first.
>
> Superseded slices-1+2 note:
>
> **Measured win: not yet clean.** Standalone seq2048 A/B (run_seq2048, back-to-back)
> was 29.19s (pre-mirror abeb43a) -> 28.19s (slice 2) = -1.0s, but that is a single
> run each, within the ~+-1s whole-process noise. The FUSED nsys f32_to_bf16 count
> dropped 92,257 -> 34,874/step, BUT that trace is CONFOUNDED: matmul_transb_mma_tiled
> (which the mirror does not touch) also fell 31,552 -> 18,074/step, so the two runs
> have different pass structure (different gradient/schedule state after regen). Do a
> clean apples-to-apples: nsys the fused K=3 at the pre-mirror commit with the SAME
> gradient files, then diff. Until then the wall-time win is attributed-but-unproven
> (forward-weight conversions are ~34% of f32_to_bf16 per the phase attribution).
>
> Original slice-1 note: seq512
> SEQ512_VERIFIED byte-identical + seq768 deep checker (train_ce 911.827393) + base
> mode exact. Convert each (layer,qkv) weight to bf16 once per outer step into a
> resident per-slot mirror, reuse across the ~32 passes; a generation stamp bumped at
> kloop_reenter invalidates it after the optimizer rewrites the weights. TRAP (libcuda
> SIGSEGV, gdb-diagnosed): kernel_args holds the ADDRESS of the devptr slot (lea), not
> the value (mov). Remaining families (attn-output, MLP fc/proj, backward) are the
> same pattern — see task #3. Original note:
> `f32_to_bf16` re-converts the CONSTANT weights to bf16 on every one of the ~32
> passes per step. Weights change once per step (after the optimizer), so converting
> them once and reusing the bf16 copy across all passes is bit-identical (same
> round-to-nearest, done fewer times). This is the known "resident bf16 mirror of
> d_frontier_source, 1.46GB" item. It removes the single biggest launch source AND
> 7.4s of GPU time. Verify at seq768 (deep checker, tolerance) + kloop_verify.
> MEMORY: +1.46GB, and the seq2048 fused run is already ~3GB over the A6000 -- but
> the A6000 is a dev proxy (H100 has 80GB), and this pairs with deleting the anchor
> (-2.72GB) for a net -1.26GB. Do the anchor first.
>
> ### #2 — delete d_reduced_anchor (-2.72GB), enables #1 locally + unblocks K=5
> Already scoped below. It holds 2.72GB to reorder one float add. Host-stage it
> through the existing 36MB d_reduce_scratch during the 156-row merge (bit-exact,
> ~0.25s/step of HtoD), OR recompute microstep 0's backward last (~1.1s/step).
>
> ### #3 — batch the elementwise / reduce launches
> rmsnorm, residual_add, rotary, accum_add_div, scalar_mul are ~57k launches/step
> combined for ~4s of GPU. Many are per-row or per-slice over the 156-row reduce and
> the 24 layers; a grid-stride kernel covering more work per launch cuts the count.
> Portable, bit-exact if the reduction order is preserved.
>
> Only after the launch count is down does more bf16 kernel work (attention_value
> 13.9s, softmax 8.65s) convert to wall time at better than ~30%.


> ### The device budget, resolved (2026-07-10). K=5 still does not fit.
>
> Real sizes, read off the failing `cuMemAlloc` requests (resolve the caller from the
> return address the `CUDA_CALL` error path prints; `nasm` emits local labels, so
> `nm` / gdb `info symbol` names the exact line — do not guess):
>
> | buffer | size | live during |
> |---|---|---|
> | Muon resident state (`muon_fused_entry.res_size_done+21`) | **10.50 GiB** | all steps |
> | `d_adamw_grad` (`adamw_fused_entry.source_fixture_done+32`, `max_gradient_end`) | **5.16 GiB** | AdamW only |
> | `d_reduced` | 2.72 GiB | merge -> Muon |
> | `d_reduced_anchor` | 2.72 GiB | backward -> merge |
> | card | 47.99 GiB | |
>
> Note `d_adamw_grad` is **5.16 GiB**, not the 2.8GB this doc used to say.
>
> Two experiments, each moving the failure rather than removing it:
> - Free the anchor at the merge (ec0c1cb): Muon's 10.50 GiB now **succeeds**, and the
>   next step's 2.72 GiB anchor re-allocation fails instead.
> - Also alternate `d_adamw_grad` (e4e39c3): the anchor re-alloc fits, K=3 runs, and
>   the 5.16 GiB grad re-alloc fails at K=5.
>
> **Conclusion: the run is genuinely short by one of these buffers, and shuffling
> lifetimes cannot fix it.** Repeated multi-GiB alloc/free also fragments.
>
> **The buffer to delete is `d_reduced_anchor`.** It exists for exactly one reason
> (see `PERSIST_BACKWARD_PARAMETER`): microstep 0 produces the *highest-ordinal*
> contribution *first*, and it must be added *last* so the float accumulation order
> matches the file reducer's, bit for bit. It holds 2.72 GiB to reorder one addition.
> Options, in order of preference:
> 1. Process the smoke row (`train_microstep == 0`) **last** in the microstep loop, so
>    the fold order is naturally ordinal. Blocker: microstep 0 also writes the verified
>    summary/probes and sets `accum_summary_saved`, which the checker keys on.
> 2. Recompute microstep 0's backward at the end of the step and fold it then. Costs
>    ~1 pass (~1.1s/step of ~35s), saves 2.72 GiB permanently, needs the probe side
>    effects suppressed on the second run.
> 3. Keep the anchor in host memory and stage it through the existing 36 MiB
>    `d_reduce_scratch` during the 156-row merge loop. No extra device memory, one
>    2.72 GiB HtoD per step (~0.25s).
>
> Until one of these lands, **no unbiased throughput number is obtainable at
> seq2048**: `(t5 - t3)/2` needs a K=5 run.


> ## THE BIGGEST ITEM, found 2026-07-10: 510,000 tiny DtoH copies per step
>
> The **unbiased** steady-state step is 45.39s (`(t5-t3)/2`; see SCOREBOARD for why
> `(t3-t1)/2` was wrong). Total GPU busy is ~16.3s. **~29s of every step is not GPU
> work.** `tools/maddog/nsys_fused_step.sh` profiles the *fused* binary (all prior
> nsys work profiled the standalone runtime, which does not show this) and
> `tools/analyze_fused_trace.py` splits the idle:
>
> | | K=3 run | per step |
> |---|---|---|
> | GPU span | 150.12s | |
> | GPU busy (kernels + memcpy) | 86.49s (57.6%) | ~28.8s |
> | **GPU idle inside the span** | **63.64s** | ~21.2s |
> | ...idle spent blocked in a CUDA API | 24.70s | ~8.2s |
> | ...idle **outside any CUDA API** (pure host) | **38.94s** | **~13.0s** |
>
> | API | total | GPU-idle | calls |
> |---|---|---|---|
> | **`cuMemcpyDtoH_v2`** | **26.78s** | **20.56s** | **1,531,667** |
> | `cuMemFree_v2` | 57.94s | 3.30s | 6,867 |
> | `cuLaunchKernel` | 3.72s | 0.19s | 704,679 |
>
> **1,530,869 of those copies are exactly 6,144 bytes** — 1,536 f32, one hidden-dim
> row. 9.43GB moved one row at a time, ~510,000 copies per step. (The *standalone*
> runtime makes 121 DtoH calls total, which is why this was invisible until now.)
>
> Localisation so far: they arrive in 148 bursts of 4k-24.5k copies; the first burst
> starts at t=57.4s, just after the first Muon kernel (t=53.1s); 786,432 of them
> fall inside the Muon kernel window; they continue past the last Muon kernel. Every
> `cuda_memcpy_dtoh` site in the runtime that survives `FUSE_RACE` has the wrong
> size, so the source is almost certainly the row-wise state streaming in
> `test_d24_muon_gate_optimizer.asm` (14 dtoh sites) and/or
> `test_d24_adamw_optimizer.asm` (10 sites).
>
> **DONE (db67429, fcce252).** gdb named it: `kloop_gather_value_embedding_rows`,
> inner loop `.tok`. It pulled the window's value-embed rows out of the resident
> AdamW state one token at a time. Replaced with a `gather_rows_f32` kernel plus one
> contiguous copy, gathering into the already-existing `d_value_stream_seed_table`
> so no device memory is added. Bit-exact: `kloop_verify` reports both
> `KLOOP VERIFIED` and `KLOOP ADAMW VERIFIED`.
>
> **Measured, partially.** K=3 wall 204.75s (pre-gather) -> 185.88s / 175.94s (two
> runs at e4e39c3) = **6.3-9.6s/step**, against ~8.9s/step of `cuMemcpyDtoH` API time
> predicted from the trace. The 9.9s spread between the two runs is the known noise.
> **No tok/s figure yet:** the unbiased steady step needs `(t5 - t3)/2` and K=5 still
> OOMs.
>
> **Memory peak, three findings.** (1) `d_reduced_anchor` (2.9GB) and
> `d_reduce_scratch` were freed only at `kloop_reenter`, i.e. across BOTH optimizer
> phases; freeing them at the merge (ec0c1cb) let Muon's ~10.5GB resident allocation
> succeed -- and the *next* step's anchor re-allocation failed instead, which
> measures the shortfall at ~one anchor, ~2.9GB. (2) `d_adamw_grad` (2.8GB) was
> pinned from step 1 to the final step. It and the anchor never need to coexist, so
> they now alternate (e4e39c3). K=3 fits; K=5 still does not. (3) The 10.5GB
> requester is `muon_fused_entry.res_size_done + 21`, resolved from the caller return
> address the `CUDA_CALL` error path prints -- `nasm` emits local labels into the
> symbol table, so `nm` / gdb `info symbol` names the exact line. Use that, always.
>
> Superseded note: The seq2048 fused K>=2 run now OOMs on
> the A6000 -- and it OOMs on the *pre-gather* commit too, whose runtime object is
> byte-identical to one that ran fine an hour earlier. The run holds ~38.5GB and then
> requests 10.5GB on a 49GB card, so it sits at ~100% and fails nondeterministically.
> **Cut the peak before benchmarking K>=2 again.**
>
> Old next step, for the record:
> At ~17.5us of latency per copy this is worth on the order of 7-9s/step, several
> times more than the entire remaining bf16 attention programme (~2s/step after the
> ~30% kernel-to-wall conversion rate). Do this before any more kernel work.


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

- **Slice 3a-i — DONE + verified on maddog (K=2).** Fused AdamW re-reads the
  runtime's FRESH per-step grad means over its incbin'd `.data` buffers at entry
  (`reload_fresh_grad`, `-DFUSE_ADAMW_CHAIN`), so the K-loop can retrain each
  step. Column-major gather unchanged. Verified via `fuse_runtime_full` (commit
  0754dbf).

- **Slice 3a-ii (remaining) — the K-step resident loop.** THE big piece: the full
  staged pipeline is FIVE stages — runtime fwd/bwd -> reduce (S1) -> AdamW ->
  Muon -> **frontier promotion** (`tests/test_d24_frontier_promotion.asm`, a
  746-line PURE-HOST re-layout, 0 cuda calls, that reads the two optimizer
  checkpoints and writes the next frontier parameter source by remapping
  checkpoint_byte_offset -> source_byte_offset per stream row). The K-step loop
  fuses all five into one resident process. Target architecture:
  ```
  init: alloc forward buffers + d_state_adamw + d_state_muon ONCE;
        load initial frontier source -> d_frontier_source (resident, on-device)
  for step 1..K:
      stage the forward's params from d_frontier_source   (today: from disk)
      forward -> backward -> reduce  (d_reduced + fresh adamw *_mean)
      AdamW 1 step  (d_state_adamw updated in place, fresh grad via 3a-i reread)
      Muon  1 step  (d_state_muon updated in place, fresh d_reduced)
      promote on-device: per stream row, dtod
              d_state[checkpoint_off] -> d_frontier_source[source_off]
  writeback: AdamW + Muon checkpoints once (+ final source)
  ```
  VERIFY: K-step fused == K staged steps (each staged step = the 5 executables,
  carrying source+checkpoints through disk; there IS a multi-step driver —
  `tools/apply_nanochat_frontier_step.py` / `gen_d24_frontier_promotion_manifest.py`).
  Components + risk order (build+verify each on maddog):
  1. **Restructure the resident optimizers to alloc-once / 1-step-per-call /
     deferred-writeback** (today: alloc d_state -> K internal steps -> writeback
     is one linear block; the loop needs the alloc+init ONCE, one step per outer
     iteration, writeback only after the last). New gate e.g. `-DFUSE_KLOOP`.
  2. **On-device promote (source re-layout) — DONE + verified on maddog**
     (`tests/test_d24_fuse_promote.asm`, `build/build_test_d24_fuse_promote.sh`,
     `tools/check_d24_fuse_promote.py`, commit 473406a). Builds the next frontier
     source (2.9GB, checkpoint layout) on-device via dtod: zero the output, pass 1
     stream-remap `out[checkpoint_off]=source[source_off]` size pbc, pass 2 Muon
     overlay `out[updated_off]=muon_ckpt[updated_off]` size pc*4. Byte-identical to
     a memmap'd reference. STILL TODO for the loop: read from the resident
     optimizer d_state instead of the checkpoint FILE, keep the output resident as
     d_frontier_source (no disk), and add the **AdamW seed re-layout** (the disk
     promote also regenerates ~7 separate seed files — wte/lm-head/lambdas/
     value-stream — from the AdamW checkpoint via write_adamw_seed; the forward
     reads those too, so the loop must regenerate them on-device as well).
     FINDING (2026-07-06): the seed regen (2b) is just slice-copies — for each of
     the 19 AdamW plan rows (kinds: 0=WTE 1=LM_HEAD 9=value-embed/layer 10/11=
     lambdas 12/13/14=misc; fields kind=3 layer=4 ckpt_off=5 pcount=9, 13 i64/row)
     copy adamw_ckpt[ckpt_off .. +pcount*4] to the kind's seed file. The disk
     promote already does this correctly (pure host); the ONLY loop-new part is
     sourcing the slices from resident d_state_adamw on-device, which is only
     testable INSIDE the loop. So 2b has no valuable standalone test — it folds
     into component 3 (the integration), NOT a separate isolated milestone. WTE +
     LM_HEAD + 12 value-embed seeds are ~200MB each (~2.8GB of seeds total), so
     the loop should regenerate them on-device (dtoh/dtod from d_state_adamw) to
     avoid a ~2.8GB/step disk round-trip, and the forward rereads them (like 3a-i).
  3. **Forward stages params from d_frontier_source (on-device)** instead of the
     disk frontier source file. RECON (2026-07-06) — much more tractable than a
     "restructure": the matrix params (the 156 frontier-stream rows) are staged by
     ONE macro `STREAM_FRONTIER_PARAMETER` (runtime ~L2086): it `sys_pread`s from
     `frontier_stream_fd` at SOURCE_BYTE_OFFSET into `frontier_stream_host` then
     `cuda_memcpy_htod` to `d_ptrs[logical_slot]`. Under FUSE_KLOOP this becomes a
     single `cuMemcpyDtoD` from `d_frontier_source[CHECKPOINT_BYTE_OFFSET]` ->
     `d_ptrs[logical_slot]` (d_frontier_source is 2.9GB CHECKPOINT layout). Init:
     alloc d_frontier_source, load the original 113MB source to device, and do the
     promote's PASS-1 stream-copy (source[src_off]->dfs[ckpt_off]) ONCE so the
     forward always reads from checkpoint offsets — component 2's pass 1 reused
     verbatim. **This half (3a, matrices) is INDEPENDENTLY VERIFIABLE at K=1:**
     staging from the resident source (== original content) must give byte-identical
     gradients/checkpoints to the disk-fed forward.
     **3a DONE + verified on maddog (K=2, commit c0417c6):** `-DFUSE_KLOOP` allocs +
     zeros d_frontier_source (2.9GB), inits it per-row (source[src_off]->host->
     dfs[ckpt_off]) after the frontier-source fd opens (~L10855), and
     STREAM_FRONTIER_PARAMETER stages via cuMemcpyDtoD from dfs[checkpoint_off].
     GOTCHA fixed: the macro's host-vs-device probe self-check compared
     frontier_stream_host (host copy) to the staged param; the dtod path skips the
     host copy, so mirror the 16 probe bytes dtoh from dfs into the host buffer.
     Both fused checkpoints byte-identical with FUSE_KLOOP on. Backward still reads
     disk (unchanged; fine for K=1 since the source is unchanged). Runtime build +
     fuse_runtime_full thread FUSE_KLOOP; default off = byte-unchanged.
     3b (the AdamW params —
     embeddings/wte, lm_head, resid/x0 lambdas, per-layer value-stream — come from
     INCBIN'd seed buffers, NOT the frontier source) needs those seeds rereaded each
     step from the promote's regenerated seed files (exactly the 3a-i reload trick,
     applied to ~6 seed types). Other `frontier_stream_fd` reads at ~L15220/L16432
     (backward/value-stream) also need the dtod swap.
  4. **Outer-loop control**: jmp from promote back to the forward; K counter in
     bss; single-context throughout (all reuse fuse_ctx). K=1 must be
     byte-identical to today's single fused step (loop-scaffold regression gate).
  Largest change in the campaign; land verified sub-slices, never a big-bang.

  **STATUS (2026-07-08): K-LOOP VERIFIED BIT-EXACT (build/build_test_d24_kloop_verify.sh).**
  The loop's step-2 reduced gradient is byte-identical to a real staged step 2
  (fused K=1 -> disk promote --carry-adamw -> standalone runtime with
  D24_FRONTIER_SOURCE_SUFFIX=step1). With K=1 byte-identical and the resident
  optimizers already proven == sequential steps, the K-step resident loop is
  correct. Verification found + fixed, in order: (1) untied WTE (own buffer +
  kind-0 feedback); (2) lambda carried flags; (3) value-embed gather from
  d_state (kind-9, per window); (4) FUSE_KLOOP_DUMP diagnostics (WRITE_OUTPUT is
  accum_replay-suppressed); (5) ROOT CAUSE of the last 3e-3: the backward's
  RELOAD_BACKWARD_PARAMETER pread stale step-0 weights from the disk source —
  swapped to dtod from d_frontier_source (grads differed top-down, layer-23 mlp
  weight-grads exactly zero-diff since they need no weight reload — the
  fingerprint that localized it).

  **STATUS (2026-07-07): the K-loop MECHANICALLY RUNS at K=2** (commits through
  9296484). `FUSE_KLOOP` + `FUSE_KLOOP_STEPS=K`. Runtime: `kloop_step` counter,
  `kloop_reenter` block (end of .text) frees the reduction scratch, resets
  per-step state (train_microstep, backward_persisted_parameter_rows, the 4 AdamW
  grad accumulators, accum_summary_saved), rebinds the replay workspace, re-runs
  the forward. Both optimizers persist d_state (alloc/init on step 1, writeback+
  free on step K), one step per outer iteration. Muon overlays its updated matrix
  params into d_frontier_source (dtod). **K=1 regression: byte-identical to the
  single fused step (verified maddog).** K=2 runs end-to-end, both checkpoints
  written. GOTCHA fixed: `muon_fused_entry` re-ran its ALLOC_EMPTY block every
  step at the small GATE_BYTES sizes, but the resident path (which resizes slot 8
  to MAX_BYTES) is skipped on steps>1 -> step-2 grad copy overflowed slot 8 ->
  cuMemcpyDtoD INVALID_VALUE. Fix: skip the entry ALLOC_EMPTY on kloop_step>1 so
  step-1's large buffers persist. (Not OOM: peak 38GB/48GB.)

  **REMAINING for a CORRECT K-loop (K=2 != 2 staged steps yet):**
  - **3b — AdamW param feedback.** Only the MATRIX params feed back into the
    forward (Muon d_state -> d_frontier_source -> staging). The AdamW params —
    lm_head_seed_in (the embedding/head; wte + lm_head are TIED, both
    wte_active_seed_ptr/lm_head_active_seed_ptr point to it), resid_lambda_seed_in,
    x0_lambda_seed_in, interlayer_x0_seed_in, + per-layer value-embed (real
    lookup) — are updated in d_state_adamw but the forward still reads the STALE
    incbin'd seed buffers. Fix: after AdamW's step, dtoh d_state_adamw[param
    slice] -> the runtime's extern seed buffers, keyed by the PROMOTION adamw plan
    (kind->param_checkpoint_byte_offset; incbin it into the AdamW .o). The next
    forward's htod then loads the updated seeds (no separate reread needed —
    update the host .data buffer in place). Seed kinds: 1=LM_HEAD (+0=WTE tied),
    10=RESID_LAMBDAS, 11=X0_LAMBDAS.
  - **3b DONE (runs)** — after each AdamW step, dtoh the seed-kind param slices
    from d_state into the runtime's global seed buffers (kind 1->lm_head_seed_in,
    10->resid_lambda_seed_in, 11->x0_lambda_seed_in), keyed by the optimizer's own
    adamw_plan. GOTCHA: the seed loop counter must live in bss (cuda_memcpy_dtoh
    clobbers r13/r14 -> counter garbage -> dtoh to a bad host addr -> silent
    segfault). Fixed (kloop_seed_row). **The full K=2 loop now runs end-to-end
    with both matrix AND AdamW feedback** (commit c45d04f); both checkpoints
    written.
  - **REMAINING: the 2-staged golden.** The current fuse_runtime_full golden is
    standalone resident-2-step = 2 steps on the SAME grad — WRONG for the loop.
    Need the real 2-step staged pipeline: (step1) fused K=1 -> adamw/muon ckpt_1;
    promote via tools/apply_nanochat_frontier_step.py -> source_step1 + carried
    seeds; overwrite the base source+seed files with the promoted ones; rebuild;
    (step2) run seeded from source_step1 CARRYING ckpt_1 -> ckpt_2. Compare the
    K-loop K=2 checkpoints to ckpt_2. (Verifies the loop == real staged training.)

## seq512 byte-identity verifier (checked in, 2026-07-09)
`tools/maddog/verify_seq512.sh` + `tools/maddog/fuse_stub.asm` are the harness
every RACE slice above was verified with, so it stops being rebuilt from scratch
each session. Push the baseline commit, then from the local clone:
```
git diff -- ptx/kernels.ptx tests/test_d24_runtime_plan_skeleton.asm > candidate.patch
scp candidate.patch tools/maddog/{verify_seq512.sh,fuse_stub.asm} \
    sebastian@maddog2020.chem.gla.ac.uk:/mnt/STORAGE7/sebastian/
ssh sebastian@maddog2020.chem.gla.ac.uk \
    'cd /mnt/STORAGE7/sebastian && nohup env BASE=<sha> bash verify_seq512.sh > v.log 2>&1 &'
```
It makes a detached worktree at BASE, hardlinks the schedule artifacts, builds the
seq512 RACE runtime `.o` (`FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_RACE=1
D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 D24_INRUNTIME_REDUCE=1 D24_LEAN=1`), links
it against a stub that supplies `adamw_kloop_d_state` / `adamw_fused_entry` /
`muon_fused_entry` and exits at the optimizer handoff (so no 25GB checkpoint
writeback), runs baseline then `git apply`s the patch and runs the candidate, and
sha256-compares the six handoff artifacts. Takes ~4 min end to end.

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

## Benchmark (2026-07-08, RTX 6000 Ada, lean trim, bounded d24 profile)
Fused K-loop (`build/bench_d24_kloop.sh`): K=1 284.8s, K=3 716.9s ->
**marginal ~216s/step**, one-time init+writeback ~69s. Staged pipeline
equivalent ~660-730s/step (runtime + AdamW + Muon + promote + checkpoint
round-trips) -> **~3x per-step speedup from the fusion**. Caveats: bounded
profile (token_rows=2) is optimizer/IO-dominated, NOT a nanochat throughput
comparison; bf16 wmma impossible here (needs token_rows %16). Next for the
nanochat race: full-token-rows profile + the tiled-smem mma kernel (current
matmul ~13% of peak) + gate the per-step 2.9GB reduced-grad emit.

## Full-width profile blocker (2026-07-08)
`nanochat_d24_speedrun_seq512` added (bounded_token_rows=512), but the bounded
runtime CANNOT link wide profiles: its host-side .bss scales ~1.64MB/token-row
(probe/staging mirrors), so rows=2048 -> 4.1GB bss, rows=512 -> 1.61GB + 0.33GB
data + ~0.9GB optimizer .o buffers = ~2.8GB total image, overflowing x86-64
R_X86_64_32S (+-2GB) relocations. Max linkable is ~112 rows — useless for a
matmul-dominated benchmark. Fix = "bss diet": convert the ~10 rows-scaled host
buffers (rows x vocab logits mirrors, probe/value-stream staging) to runtime
mmap allocations (pointer indirection instead of absolute [buf] addressing).
Until then the tiled-smem mma kernel is benchmarkable standalone
(bench_mma_matmul.asm) and its win transfers directly.

## Full-width results + race roadmap (2026-07-08)
- Tiled smem wmma kernel landed: 0.074ms vs 0.197ms naive at 1024x768x3072
  (2.7x, 13%->33% of bf16 peak), verified. NOT yet wired into the runtime's
  launch sites (grid/block change; irrelevant until overhead falls, below).
- bss diet landed + REVERIFIED bit-exact (kloop_verify green after the 43-site
  mmap conversion).
- FIRST full-width d24 runs (seq512, bf16+lean, RTX 6000 Ada):
  bootstrap pass 476s; fused K-loop K=1 518.9s, K=3 1186.3s ->
  **marginal 333.7s/step** (16,384 tokens/step => ~49 tok/s).
- DECOMPOSITION: ~203s/step is the resident optimizer+fixed cost (measured on
  the bounded profile); ~131s is 32 full-width fwd/bwd passes. At the tiled
  kernel's 65 TFLOP/s the step's 71.8 TFLOP of matmul is ~1.1s -> the fwd/bwd
  is ~99% NON-matmul overhead (per-pass re-staging of all 156 params, probe
  dtoh mirrors, sync-per-launch). nanochat-equivalent on this GPU ~15k tok/s.
- THE RACE ROADMAP, quantified: (1) LEAN-BUILD fast path — compile out probe
  mirrors/self-checks + stage params once per step instead of per pass (the
  loop already holds them resident in d_frontier_source!) -> targets the 131s;
  (2) amortize the optimizer: nanochat spends the same optimizer work on 64x
  more tokens/step — raise tokens/step (bigger microbatch rows or more rows
  per pass, 48GB allows it) -> targets the 203s; (3) wire the tiled kernel into
  the runtime launch sites; (4) async/streamed launches. (1)+(2) are the
  orders-of-magnitude items.

## Session 2026-07-08 part 3 (all verified + pushed)
- **HARD RULE: no nvcc.** All 3 nvcc-generated kernels replaced with hand-written
  PTX; .cu files deleted; kernels.ptx is 100% hand-authored. The hand-written
  tiled matmul is 20% FASTER than nvcc's codegen: 0.0611ms at 1024x768x3072
  (3.1x naive, ~40% of 4080 bf16 peak). Backward pair fixture-verified.
- **FUSE_PROFILE** phase timers (P<F|A|M> ns lines). Real split of the seq512
  step: F(fwd/bwd+reduce) ~89%, AdamW ~20-26s, Muon+promote ~4s. The old
  "203s optimizer" attribution was wrong — optimizers are nearly free.
- **Persist gate** (skip per-microstep grad-image dtoh+pwrite, ~93GB/step,
  K-loop only): F 356->284s, marginal step ~334->~308s (bf16). REVERIFIED
  bit-exact (KLOOP VERIFIED; K=1 also VERIFIED). NOTE: first re-verify gave a
  false MISMATCH from stale shared d24_* files after seq512 runs — the two
  profiles share prefix-independent filenames; always rerun cleanly.
- NEXT (the remaining 284s F): finer FUSE_PROFILE marks inside the pass to
  split probe-dtoh/checksums vs sync-per-launch vs f32 attention/backward
  kernels vs CE host loop; then kill the top item. Also: wire the tiled kernel
  into the runtime's matmul launch sites (grid N/64 x M/64, block 128).

## nsys attribution of the seq512 step (2026-07-08, K=1, bf16+lean, ~292s)
GPU kernels TOTAL only ~24s. API: dtoh 83s/158K calls (probe mirrors — lean
skips file writes but NOT the dtoh+checksums), ctxSync 25s/143K, htod 5.2s,
alloc+free 9.6s/28K (per-pass workspace churn), launch 4.5s/617K(!) incl 393K
kv_cache_append. Kernel top: naive mma 5.2s (tiled swap -> ~1.7s), f32
matmul_transb 4.1s/4669 calls (non-bf16 sites incl LM head), kv_cache_decode_
attention 3.7s (the training forward runs generation-style KV attention!),
attention_scores_f32 3.3s, f32_to_bf16 0.9s/81K. Residual ~140s = host work
(CE loop over 512x32768 logits/pass, staging logic) + serialization gaps.
ATTACK ORDER: (1) FUSE_RACE gate for probe dtoh+checksum blocks (83s+syncs;
blocks must be gated WHOLE — many probes 'jne fail' against expectations);
(2) host CE/residual host work (move CE to device / skip val CE in race);
(3) persistent per-pass workspaces (alloc once, 9.6s + gaps); (4) tiled-mma
swap at launch sites (grid N/64 x M/64, block 128); (5) batch kv_cache_append
(393K launches) / question KV machinery in training forward; (6) bf16 the
remaining f32 matmul sites. Per-pass split (p/w/b marks): fwd+head 2.85s/pass,
bwd+reduce 6.29s/pass.

## FUSE_RACE probe-mirror gate — the 83s/800GB item (mapped, ready to build)
nsys mem: **799.5GB dtoh per seq512 step** (158,619 copies, avg 5MB, max 201MB)
= 62.6s GPU memcpy + API overhead -> the 83s. dtod (staging/reloads) is only
1.2s — fine. The runtime has **123 `call cuda_memcpy_dtoh` sites**: 34x
RMS_PROBE_BYTES, 4x MLP_PROBE, 2x LM_HEAD_LOGIT(67MB), 1x LM_HEAD_SAMPLE(201MB),
2x QKV_WEIGHT_SAMPLE, ~70 dynamic-size (mov rdx,[...]) — the dynamic per-slice
ones carry the bulk. PLAN: -DFUSE_RACE gates each probe dtoh BLOCK (the dtoh +
its dependent checksum/copy/cmp-jne-fail consumers must be skipped together;
many probes fail-check against expectations). KEEP alive under FUSE_RACE: the
CE-loss logits dtoh (training loss; later move CE to device), ce_loss_record,
the 4 AdamW mean-grad accum feeds (adamw_grad_accumulate sources — needed each
step by the fused AdamW reread), kloop seed-feedback dtoh's, ve-gather dtoh's,
prof marks. Approach: go site-by-site (123), python-transform where blocks are
regular; verify with (a) K=1 seq512 run completing + loss identical to
non-race build, (b) kloop bit-exact verify runs the NON-race build (unaffected).
Expected: F 284s -> ~100-140s (dtoh 83s + sync share + fewer gaps).
Then: host-CE + workspace persistence (alloc/free 9.6s + gaps) + kv_append
batching (393K launches) + bf16 the 4.1s f32 matmul sites; then AMORTIZATION
(more microsteps/step once per-pass cost is lean).

## Tiled-swap measured in the loop (2026-07-09): -49s/step
seq512 K=1 with the tiled kernel at all 5 sites: fwd+head 91.2->52.3s/step,
bwd+reduce 201.4->191.2s, no failures. Pass work 292.6->243.5s. Note the
BACKWARD still uses the naive one-warp backward_a/b wmma kernels — tiled
backward variants are a further win later. dtoh census per macro: the heavy
per-layer-per-pass probe dtoh's live in 15 RUN_* stage macros (26 sites) + 92
top-level; FUSE_RACE gates the macro bodies first (max coverage, min edits).

## FUSE_RACE progress (2026-07-09): 5/114 blocks gated, full site map
-DFUSE_RACE threaded (env FUSE_RACE=1); 5 probe_out->RECORD_* blocks wrapped.
dtoh site classification (123 total): 71 write_output-feeds, 19 validate
(cmp/jne fail), 13 checksum->summary, 6 other-checksum, 5 record (DONE),
7 sample_store (KEEP: feed backward_all_* -> adamw means), 2 adamw_mean_feed
(KEEP). Remaining work: wrap the 109 skippable blocks class-by-class with
tight per-class regexes (window-bounded, non-greedy, REVIEW match counts —
blocks vary; over-greedy wrapping can swallow live code between dtoh and the
consumer). Validate: RACE K=1 completes + CE plausible; non-RACE build byte-
unchanged; kloop_verify uses non-RACE (unaffected). Expected: ~800GB/step
dtoh -> near zero for probe classes; F 243 -> ~120-150s.

## FUSE_RACE first measurement (2026-07-09): -83s/step
seq512 K=1 race trim: fwd+head 52.3->43.4s, bwd+reduce 191.2->117.5s; pass work
243.5->160.9s (-83s == the dtoh attribution). Step ~334->~186s cumulative
(persist gate + tiled kernel + 79-block probe gate); ~88 tok/s. Remaining in
the 160.9s: validate-class dtoh blocks (19; per-layer full-activation verify
loops ending jne fail), checksum-summary (13+6), host CE loop, 393K kv_append
launches, alloc/free churn, naive backward mma kernels.

## FUSE_RACE pass 2 measurement (2026-07-08): -91s/step, K=1 wall 192s
13 more blocks gated (validate/checksum classes; the three verify-loop gates
widened past the loop back-edge so RACE builds don't reference compiled-out
labels; rbx checksum init hoisted out for deterministic summaries). Measured
seq512 race K=1 (commit 0b372eb): wall 283->192s; fwd+head 43.4->27.9s
(avg 0.87), bwd+reduce 117.5->61.9s (avg 1.94); fails none. Pass work now
89.8s; ~102s non-pass (staging + optimizer + promote + one-time verifies).
~85 tok/s. 31 dtoh sites remain ungated (mostly small/one-time or entangled).

## Fresh nsys attribution on the pass-2 RACE build (2026-07-08, wall 209s under nsys)
GPU kernels are only ~19.6s of the ~192s step. API totals: dtoh 21.9s/248GB/
49K calls (max single 201MB = lm-head grad; med 3.1MB = per-layer probes
still ungated), ctxSync 20.3s/147,759 calls, alloc+free 6.7s/14K each,
htod 3.5s/51.5GB (incl. 201MB lm-head weight re-upload per pass), launches
2.8s/621,678 (kv_cache_append alone 393K at 981ns GPU each). DtoD: 650GB/step
(39K copies avg 16.6MB) = the per-pass parameter staging from d_frontier_source
-- weights only change once per step, so 31/32 of that traffic is redundant.
GPU kernel whales: naive f32 matmul_transb 3.9s/4669 calls, kv_cache_decode_
attention 3.4s/768, attention_scores_f32 3.0s, attention_value_f32 1.5s,
f32_to_bf16 0.9s/81K launches. Residual ~115s is host work between calls
(CE x87 loop = 537M gen_exp_f32 calls/step, sample stores, plan loops).
BIG STRUCTURAL CANDIDATE: zero-copy staging -- point d_ptrs slots at
d_frontier_source + checkpoint_off instead of dtod-staging read-only weights
per pass (weights are read-only in fwd/bwd; optimizer updates frontier source
in place). Kills 650GB DtoD + its launches/syncs.

## Device CE measured (2026-07-08, commit 03a4ee5): fwd+head 27.9->19.9s
seq512 race K=1: wall 194s (flat vs 192 -- bwd segment bounced 61.9->69.3s,
looks like run variance/GPU contention; the removed work was all in fwd).
fwd+head avg 0.87->0.62s confirms the CE x87 loop + 64MB logits dtoh gone.

## LM-head workspace persist (RACE): buffers survive passes
The head allocs were already null-guarded; the per-pass FREE_DEVICE_PTRs
defeated it. Under FUSE_RACE the five f32 head buffers now persist across
passes (targets still re-uploaded per window via .lm_head_targets_refresh);
kloop_reenter frees the weight copy (and bf16 mirrors when enabled) so each
step re-uploads the optimizer-refreshed weights. Kills the 201MB/pass weight
htod (6.4GB/step -> 201MB/step) + 4 alloc/free pairs per pass. Verified
local bounded RACE K=1: loss identical pre/post (68.989494).

## RACE K>=2 fixed + verified (2026-07-08)
The persist build's error 700 was a real lifetime bug: d_lm_head_dres2 becomes
d_backward_res2 and is freed every pass, but the persistent-allocation branch
skipped recreating it after pass 1. It is per-pass again; the intended five
head buffers still persist. Two probe gates also dropped live AdamW inputs
(terminal transition scalars and the accumulated x0 gradient); their tiny DtoH
copies now remain while only checksums/files are gated. The earlier base-build
silent exit was a false lead from stale seq512 mean-gradient incbins sharing
prefix-independent d24_* paths with the bounded profile: rebuild AdamW after
the matching runtime refreshes those files. On maddog, bounded RACE K=2 now
completes (146.76s), and its 13.9GB AdamW + 11.3GB Muon checkpoints are both
byte-identical to a fresh non-RACE K=2 run (154.46s).

## Device LM-head gradient accumulation (RACE, 2026-07-08)
The existing hand-written PTX accum_add_div_f32 now sums each 201MB LM-head
gradient into a device accumulator; scalar_mul computes the mean in place.
Only the final mean crosses DtoH once per step for the fused AdamW handoff
(6.4GB/step -> 201MB/step), and the 32 host loops over 50M floats are gone.
Bounded K=1: the 201MB mean image is byte-identical to the non-RACE host path,
as are CE and the full 13.9GB AdamW checkpoint. Steady-state fwd+head profiling
drops ~85->41ms/pass (~1.4s/32 passes); whole-process wall stays ~115.6s because
the bounded run is dominated by ~25GB of final optimizer checkpoint writeback.

## Direct forward parameter binding (RACE, 2026-07-08)
For the first 23 layers, STREAM_FRONTIER_PARAMETER now points each read-only
logical weight slot directly at d_frontier_source+checkpoint_off instead of
copying into frontier scratch. The terminal layer still stages its seven rows:
its backward block begins before any RELOAD_BACKWARD_PARAMETER, so those owned
physical buffers must contain the terminal weights. Each later backward reload
also restores the shared logical slot to owned scratch (the first candidate
missed both lifetime rules: CE matched but matrix gradients did not).
This removes 2.604GB/pass, 83.35GB + 4,768 DtoD calls per 32-pass step. Bounded
steady-state fwd+head drops ~40.6->36.8ms/pass. The 2.9GB reduced gradient and
201MB LM-head mean are byte-identical; SHA-256 matches for both the 13.9GB AdamW
and 11.3GB Muon checkpoints. The remaining majority of the measured ~650GB
DtoD is backward reload/recompute traffic and needs a separate ownership-safe
slice.

Sized attack list (all now landed):
- DONE — host CE loop: compute_ce_loss does 512x32768 elements with a CALL to x87
  gen_exp_f32 PER ELEMENT = 16.7M calls/pass, 537M/step, plus the 64MB/pass
  logits dtoh that feeds it. Fix: hand-written PTX ce_loss kernel (per-row
  logsumexp + target gather, per-row losses out, host sums 512 floats).
- DONE — LM-head grad host accumulation: 201MB/pass dtoh (d_lm_head_grad) +
  adamw_grad_accumulate host loop over 50M floats/pass. AdamW side never got
  the S1 on-device treatment. Fix: device-side accumulate kernel.
- DONE — LM-head workspace churn: d_lm_head_{targets,grad,dlogits,logits,weight}
  (~730MB incl. 201MB weight) FREE_DEVICE_PTR'd every pass and re-alloc'd +
  weight re-uploaded HtoD. Fix: persist across passes (workspace persistence).
- DONE — dlogits 64MB/pass dtoh gated under FUSE_RACE (only fed a lean-suppressed
  write; backward reads d_lm_head_dlogits on device) — in pass 3 commit.

## Backward MMA benchmark baseline (2026-07-08)
`bench_mma_matmul.asm` now times the existing hand-written one-warp backward
tensor-core kernels (`matmul_transb_mma_backward_a/b`) at the same
1024x768x3072 shape as the forward benchmark. Verification:
`bash build/build_test_mma_matmul.sh` passes the correctness fixture for forward
wmma/strip/tiled plus backward_a/backward_b. Measured 200-launch totals on the
local CUDA path: f32_tiled 370.737ms (1.854ms/launch), bf16_scalar 357.393ms
(1.787ms/launch), bf16_mma 38.647ms (0.193ms/launch), bf16_mma_strip 30.363ms
(0.152ms/launch), bf16_mma_tiled 12.280ms (0.0614ms/launch),
bf16_mma_backward_a 44.500ms (0.222ms/launch), bf16_mma_backward_b 45.320ms
(0.227ms/launch). Finding: the backward pair is still one-warp/16x16 and ~3.6x
slower than the smem-tiled forward kernel on the same geometry, so tiled
backward variants are the next kernel-side improvement candidate.

## Tiled backward MMA standalone kernels (2026-07-08)
Added hand-written PTX smem-tiled backward kernels
`matmul_transb_mma_backward_a_tiled` and `matmul_transb_mma_backward_b_tiled`.
They use the same 128-thread / 64x64 CTA shape as the tiled forward kernel, with
zero-fill guards for partial 64-wide contract/output chunks so the existing
32x64x48 fixture verifies them without changing fixtures. Verification:
`bash build/build_test_mma_matmul.sh` passes forward wmma/strip/tiled plus
backward naive/tiled checks. Measured 200-launch totals on the local CUDA path:
backward_a one-warp 44.553ms (0.223ms/launch) vs tiled 15.597ms
(0.078ms/launch), backward_b one-warp 45.815ms (0.229ms/launch) vs tiled
12.286ms (0.061ms/launch). Next: wire these into the runtime backward launch
sites (`grid K/64 x M-or-N/64`, `block 128`) and verify d24 reduced-gradient /
checkpoint identity on maddog.

## Runtime tiled backward MMA wiring (2026-07-08)
The d24 runtime now loads `matmul_transb_mma_backward_a_tiled` /
`matmul_transb_mma_backward_b_tiled` for the bf16 frontier backward branches and
uses the matching 64x64 launch geometry (`grid ceil(K/64) x ceil(M-or-N/64)`,
`block.x=128`) at all six backward_a/b sites: macro projection pair, MLP proj
pair, MLP fc pair, attention-output pair. F32 fallback paths are untouched.
Verification: local `bash build/build_test_all_ptx.sh` passed. On maddog, a
clean worktree ran `nanochat_d24_speedrun_seq512` with `D24_FORWARD_BF16=1`,
`D24_FRONTIER_BF16=1`, `D24_INRUNTIME_REDUCE=1`, `D24_LEAN=1`: first the
one-warp runtime baseline, then the tiled-backward candidate. The 2.8GB reduced
gradient, all AdamW handoff means (`x0`, transition scalars, value-stream,
LM-head), and CE mean were byte-identical (`TILED_BACKWARD_RUNTIME_SEQ512_VERIFIED`).
Because the optimizers and their inputs are unchanged byte-for-byte, downstream
checkpoints are unchanged by construction.

## RACE backward workspace persistence (2026-07-08)
Under `FUSE_RACE`, row-local backward scratch now allocates once and persists
across the step's backward rows/microsteps, then is freed before reduce/optimizer
handoff. Persisted buffers are only true scratch/gradient workspaces
(`d_backward_mlp_activation`, MLP/FC/output/projection weight-gradient scratch,
LN/attention/QKV/probs/value-gate scratch). Ownership handoff buffers remain
per-pass/per-row (`d_backward_res2`, `d_backward_transition_*`,
`d_backward_x0_accum`) to avoid aliasing semantic gradients.

Verification: local non-RACE `bash build/build_test_d24_runtime_plan_skeleton.sh`
passed (`runtime_train_ce_loss_mean=68.989494`), local
`bash build/build_test_all_ptx.sh` passed, and a local RACE fused-runtime object
set compiled+linked. On maddog, a clean worktree compared origin `5c12eb5`
against the candidate at `nanochat_d24_speedrun_seq512` with
`D24_FORWARD_BF16=1`, `D24_FRONTIER_BF16=1`, `D24_INRUNTIME_REDUCE=1`,
`D24_LEAN=1`, `FUSE_KLOOP=1`, `FUSE_RACE=1`, `FUSE_PROFILE=1`. The verifier
linked the standalone runtime with an `adamw_kloop_d_state` data stub so it
exercised forward/backward/reduce and emitted handoff artifacts without writing
the 25GB optimizer checkpoints. Baseline runtime elapsed 88.92s; candidate
elapsed 81.93s. SHA-256/cmp matched for the 2.8GB reduced gradient, x0 mean,
transition-scalar mean, value-stream mean, LM-head mean, and CE mean
(`BACKWARD_WORKSPACE_RACE_SEQ512_VERIFIED`).

## RACE context-sync bypass (2026-07-08)
Under `FUSE_RACE`, `cuda_ctx_synchronize` now aliases to a local no-op in the
runtime object. This removes the explicit per-launch context-wide barrier while
leaving non-RACE diagnostics on the real CUDA synchronize wrapper; dependency
ordering still comes from CUDA's default stream plus the remaining synchronous
DtoH/DtoD/HtoD/free calls. This is intentionally RACE-only because async kernel
errors may surface later at a blocking API call.

Verification: local `bash build/build_test_all_ptx.sh` passed, local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494`, and the local RACE fused object set
compiled+linked. On maddog, a clean worktree compared origin `94c0ce5` against
the candidate at `nanochat_d24_speedrun_seq512` with `D24_FORWARD_BF16=1`,
`D24_FRONTIER_BF16=1`, `D24_INRUNTIME_REDUCE=1`, `D24_LEAN=1`, `FUSE_KLOOP=1`,
`FUSE_RACE=1` (no `FUSE_PROFILE`, so elapsed wall time is comparable). The same
standalone-runtime verifier with an `adamw_kloop_d_state` data stub reported
baseline 88.74s vs candidate 87.52s. SHA-256/cmp matched for the 2.8GB reduced
gradient, x0 mean, transition-scalar mean, value-stream mean, LM-head mean, and
CE mean (`RACE_SKIP_SYNC_SEQ512_VERIFIED`). Finding: the explicit syncs are not
the remaining dominant wall item in this runtime-only path; much of their cost
is already hidden/replaced by nearby blocking copies/frees.

## RACE KV-cache sidecar skip (2026-07-08)
The full-window frontier forward rebuilt a generation-style KV-cache sidecar in
training runs: preserve the final Q row, append every in-window K/V token, then
decode final-token attention and (in non-RACE) compare it to normal full-window
attention. Search confirmed the training/backward path does not consume
`d_kv_*`; normal attention/backward uses `d_attention_scores`,
`d_attention_probs`, and frontier buffers. Under `FUSE_RACE`, the runtime now
skips `RUN_FORWARD_KV_PRESERVE_Q`, `RUN_FORWARD_KV_CACHE_DECODE`, and the four
sidecar allocations/frees. Non-RACE keeps the sidecar and its equivalence output
checks. Incremental generation decode uses the separate `d_dec_*` path and is not
changed.

Verification: local `bash build/build_test_all_ptx.sh` passed, local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494`, and the local RACE fused object set
compiled+linked. On maddog, a clean worktree compared origin `1309fd0` against
the candidate at `nanochat_d24_speedrun_seq512` with `D24_FORWARD_BF16=1`,
`D24_FRONTIER_BF16=1`, `D24_INRUNTIME_REDUCE=1`, `D24_LEAN=1`, `FUSE_KLOOP=1`,
`FUSE_RACE=1`. The standalone-runtime verifier reported baseline 89.86s vs
candidate 81.43s. SHA-256/cmp matched for the 2.8GB reduced gradient, x0 mean,
transition-scalar mean, value-stream mean, LM-head mean, and CE mean
(`RACE_SKIP_KV_SIDECAR_SEQ512_VERIFIED`).

## RACE forward diagnostic DtoH gate (2026-07-08, seq512 VERIFIED — biggest single win)
Under `FUSE_RACE`, the runtime now skips six remaining forward diagnostic
host-mirror/checksum blocks: score probes, attention probability probes,
attention-value probes, attention-output projection probes, res1 probes, and the
successor transition-norm probe. The kernels still run and leave the same device
tensors for backward; only diagnostic summaries/files are suppressed. Non-RACE
keeps the full host mirrors and checksum/file outputs.

Verification: local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494`; local `bash build/build_test_all_ptx.sh`
passed. seq512 verification completed 2026-07-08 (maddog was back; the earlier
ssh failure was transient): /tmp/verify_fwd_diag.sh compared baseline 32d43c8
vs candidate 5d7ed35 with the standalone-runtime + exit-stub verifier on
CUDA_VISIBLE_DEVICES=1 (A6000). All six artifacts byte-identical (2.8GB reduced
gradient, x0/transition-scalar/value-stream/LM-head means, CE mean):
RACE_FWD_DIAG_SEQ512_VERIFIED. Elapsed: baseline 98.64s -> candidate 36.51s —
the six forward probe mirrors (score/probs/attn-value/attn-out/res1/transition-
norm, MBs per layer per pass) were the largest single runtime wall item found
so far.

## Cumulative measurement at HEAD (2026-07-08, tiled_run config, device 0 Ada)
seq512 race K=1 wall: 334s (campaign start) -> 283 -> 192/194 -> 130s at
1f3fab3 (fwd bf16 + all RACE slices; fail-lines 0). ~126 tok/s.
K=3 wall: 273s, fail-lines 0 -> MARGINAL STEP = (273-130)/2 = 71.5s
(~229 tok/s at 16384 tok/step); fixed per-process overhead (staging +
one-time checkpoint writeback) = ~58.5s, amortizes across K. Campaign
marginal progression: ~334s/step start -> 71.5s/step = 4.7x.

RE-MEASURED at 9110619 (2026-07-09, post recompute-scratch + reload-bind +
all parallel-agent slices): K=1 wall 137s (cross-session box variance vs
130), K=3 wall 240s -> MARGINAL STEP = (240-137)/2 = 51.5s (~318 tok/s),
fail-lines 0 both. Campaign marginal: ~334 -> 71.5 -> 51.5s/step = 6.5x.
NEXT: fresh nsys on this binary to re-attribute the remaining 51.5s
(candidates: naive f32 attention family ~6s GPU, residual ~230K launches,
remaining host work, optimizer phases ~25s).

## RACE tiny diagnostic API roundtrip gate (2026-07-09, seq512 VERIFIED)
Two RACE-only diagnostic roundtrip classes are now skipped: (1) the
`STREAM_FRONTIER_PARAMETER` 16-byte host mirror + device self-check after each
resident-source bind, and (2) the per-frontier-row 16-byte probe HtoD +
`vec_copy` launch + DtoH + checksum. These do not feed training state; the
device tensors and forward/backward/reduce path are unchanged. Non-RACE keeps
both checks.

Verification: local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494`; seq512 RACE fused-runtime object compiled
with `BENCHMARK_PREFIX=nanochat_d24_speedrun_seq512`, `D24_FORWARD_BF16=1`,
`D24_FRONTIER_BF16=1`, `D24_INRUNTIME_REDUCE=1`, `D24_LEAN=1`, `FUSE_KLOOP=1`,
`FUSE_RACE=1`; local bounded RACE K-loop object linked with the
`adamw_kloop_d_state` stub and exited 0; `./build/test_all_ptx` exited 0.
Remote seq512 verification on maddog (`CUDA_VISIBLE_DEVICES=1`,
`nanochat_d24_speedrun_seq512`, bf16+lean+in-runtime-reduce+K-loop+RACE)
reported baseline `3f64bd0` 35.06s vs candidate `b3b437c` 33.74s, with
byte-identical required artifacts:
`d24_frontier_reduced_parameter_grads_f32.bin`,
`d24_frontier_backward_x0_mean_f32.bin`,
`d24_frontier_backward_all_transition_scalars_mean_f32.bin`,
`d24_frontier_backward_all_value_stream_samples_mean_f32.bin`,
`d24_lm_head_weight_grad_mean_f32.bin`, and `d24_train_ce_loss_mean.bin`.
Marker: `RACE_TINY_DIAG_SEQ512_VERIFIED`.

Fresh nsys on `b3b437c` (same seq512 RACE config, standalone runtime linked
with the `adamw_kloop_d_state` stub) re-attributed the remaining time to host
copy/API first, not DtoD: `cuMemcpyHtoD_v2` 9.32s API / 24,021 calls,
`cuMemcpyDtoH_v2` 9.00s API / 5,544 calls, `cuLaunchKernel` 1.09s API /
195,351 calls. GPU memcopy time was HtoD 3.018s / 28.15GB and DtoH 2.496s /
20.47GB. Dominant remaining DtoH sizes were 12,582,912 bytes (679 copies,
8.54GB, MLP-proj sample class) and 3,145,728 bytes (3,789 copies, 11.92GB,
activation/weight sample class). DtoD is now negligible in this profile
(~6ms GPU time / 3.28GB), so the next high-confidence slice is diagnostic
sample DtoH, not another reload-bind pass.

## RACE backward diagnostic sample DtoH gate (2026-07-09, seq512 VERIFIED)
Under `FUSE_RACE`, the backward now skips diagnostic-only DtoH + checksum +
host sample-store + per-row file writes for the MLP-proj, MLP-FC, attention
output, Q/K/V projection, and value-gate weight sample blocks. The actual
gradient path is unchanged: every affected block still calls
`PERSIST_BACKWARD_PARAMETER`, so the in-runtime reduced gradient and optimizer
handoff remain live. Non-RACE keeps the original diagnostics. RACE also skips
the final all-row diagnostic sample file writes for those disabled buffers so a
non-lean RACE debug run does not emit stale samples.

Kept semantic/KEEP outputs live: reduced parameter gradient, x0 mean,
transition-scalar mean, value-stream-sample mean, LM-head grad mean, and train
CE mean. Value-stream sample DtoH is intentionally still live because it feeds
`d24_frontier_backward_all_value_stream_samples_mean_f32.bin`; removing that
needs a separate device/host accumulation parity slice.

Verification: local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494`; seq512 RACE object compile passed via
`FUSE_MUON_BUILD=1` using `BENCHMARK_PREFIX=nanochat_d24_speedrun_seq512`,
bf16+frontier-bf16+in-runtime-reduce+lean+K-loop+RACE. Local GPU PTX runtime
was not counted because `./build/test_all_ptx` failed at `cuInit` error 304.
Remote maddog verifier applied the candidate patch to a detached `b3b437c`
worktree and compared the six required artifacts byte-for-byte: baseline
31.06s vs candidate 24.76s, all six artifacts OK. Marker:
`RACE_BACKWARD_SAMPLE_DIAG_SEQ512_VERIFIED`. This is the current best measured
single-step seq512 runtime for the RACE standalone verifier.

Fresh nsys on `649a836` showed the sample gate did what it was supposed to do:
the prior 12.6MB and 3.1MB diagnostic DtoH classes collapsed. Remaining DtoH
was ~1.29GB total (mostly semantic value-stream/x0/KEEP paths). The new top
copy class was HtoD: 24,311 `cuMemcpyHtoD_v2` calls, 11.59s API time, with
3,145,728-byte copies accounting for 7,450 calls / 23.44GB / 2.217s GPU copy
time. The active sources are immutable seed buffers (`value_stream_seed_*` and
`interlayer_x0_seed_in`) repeatedly uploaded into activation scratch.

## RACE resident seed DtoD staging (2026-07-09, seq512 VERIFIED)
Under `FUSE_RACE`, immutable value-stream seeds and the interlayer-x0 seed now
live on device after manifest loading. A new device value-stream seed table is
populated once from the existing host `value_stream_seed_layer_table`; a device
copy of `interlayer_x0_seed_in` is populated once as well. The training/replay
call sites that previously uploaded those seed buffers with 3.1MB HtoD copies
now use DtoD copies from the resident seed buffers. Non-RACE still uses the
original host seed pointers and HtoD copies, and decode gather remains HtoD
because it copies only `DEC_ROW_BYTES`, not full activation rows.

Verification: seq512 RACE object compile passed locally via `FUSE_MUON_BUILD=1`
with bf16+frontier-bf16+in-runtime-reduce+lean+K-loop+RACE. Local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494`. Remote maddog verifier applied the
candidate patch to a detached `649a836` worktree and compared the six required
artifacts byte-for-byte: baseline 24.25s vs candidate 21.37s, all six artifacts
OK. Marker: `RACE_SEED_RESIDENCY_SEQ512_VERIFIED`. This is the current best
measured single-step seq512 runtime for the RACE standalone verifier.

Fresh nsys on `cc78a98` confirmed the seed-residency slice: 3,145,728-byte
HtoD fell from 7,450 calls / 23.44GB to 57 calls / 0.179GB; the same row-sized
traffic is now 7,418 DtoD calls / 23.34GB but only ~0.046s GPU time and
~0.071s API. Remaining copy/API pressure is split between semantic DtoH and
small microbatch HtoD: `cuMemcpyDtoH_v2` 1,146 calls / 6.44s API, dominated by
402 row-sized DtoH copies (1.265GB), and `cuMemcpyHtoD_v2` 16,918 calls /
6.29s API, dominated by 8,274 131KB microbatch/window copies plus one-time
weight uploads. GPU kernels are now the same major math family as before
(`matmul_transb`, attention score/value, tiled MMA, f32->bf16); copy API is
still worth attacking first.

LANDED + VERIFIED: device-side value-stream mean accumulation. The remaining
row-sized DtoH feeds `d24_frontier_backward_all_value_stream_samples_mean_f32.bin`,
so it cannot be blindly skipped. The safe shape is a RACE-only
`d_value_stream_accum` rows buffer, per-row `accum_add_div_f32` into the row
offset as each `d_backward_value_stream` is produced, final device `scalar_mul`
by `1/train_microstep_count`, then one rows-scaled DtoH for the existing
`WRITE_OUTPUT_KEEP_PTR` handoff.

## RACE device value-stream mean accumulation (2026-07-09, seq512 VERIFIED)
The RACE multi-microstep path now keeps all 24 value-stream gradient rows in a
resident device accumulator. Each backward row adds directly from
`d_backward_value_stream`; the old 402 row-sized DtoH copies, host checksums,
sample stores, and host accumulation loops are skipped. Finalization scales the
75.5MB device sum once and performs one DtoH into the existing AdamW/file
handoff. The accumulator is lazily allocated so it does not perturb earlier
large allocations, and K-loop re-entry zeros it before the next step.

The first implementation exposed two shared-state hazards. First, CUDA calls in
the new value-stream finalizer clobbered caller-saved `xmm1`, so the common mean
factor is now saved before any device launch and reused by both value-stream and
LM-head scaling. Second, using the generic reduction argument cells changed
`reduce_divisor` from the active microstep divisor 32 to 1; the next parameter
row became exactly 32x too large, with the first reduced-gradient difference at
checkpoint byte 201,326,592. The value-stream launch now has dedicated
destination/divisor/count cells and does not mutate parameter-reducer state.

Verification: local seq512 RACE object build passed with bf16,
frontier-bf16, in-runtime reduction, lean mode, K-loop, and Muon fuse linkage.
The full non-RACE runtime/checker passed with unchanged
`runtime_train_ce_loss_mean=68.989494`. Remote maddog verification applied the
candidate to detached `cc78a98` twice: 22.44s -> 20.44s, then an exact-final
rerun at 21.78s -> 20.65s. Reduced parameters, x0 mean, transition mean,
value-stream mean, LM-head mean, and CE mean were byte-identical. Marker:
`RACE_VALUE_STREAM_ACCUM_SEQ512_VERIFIED`.

FOLLOW-UP: K-loop steps after step 1 repoint host value-embedding seed rows from
resident AdamW state. Refreshing `d_value_stream_seed_table` at that boundary is
a separate correctness slice and needs its own K=2 artifact verification.

Fresh nsys on `2fe3d45` (seq512 RACE standalone) showed the value-stream DtoH
class collapsed: DtoH is now 643 calls / 169.7MB, but still 4.84s of API time
because the remaining synchronous copies serialize outstanding work. HtoD is
13,572 calls / 4.94GB / 5.03s API. The two dominant high-count HtoD classes are
6,618 x 131,072-byte rotary-table uploads and 6,620 x 96-byte resid/x0-lambda
seed uploads. GPU math is now led by `matmul_transb` 2.59s,
`attention_scores_f32` 2.29s, `attention_value_f32` 1.09s, tiled MMA 1.01s,
and f32->bf16 0.75s. The dominant remaining DtoH count is 525 x 8-byte
transition-scalar gradients.

## RACE replay seed residency (2026-07-09, seq512 VERIFIED)
Backward recomputation no longer re-uploads immutable rotary sin/cos tables in
RACE; the tables allocated and initialized before the frontier pass remain
resident. Residual- and x0-lambda seed vectors now have two dedicated resident
device copies. Transition replay uses 96-byte DtoD copies from those buffers
instead of synchronous HtoD. K-loop re-entry refreshes both resident lambda
buffers once after AdamW copies the updated seed vectors back to the runtime.
Non-RACE retains the original host uploads.

Verification: local seq512 RACE fuse object compiled; the full non-RACE
runtime/checker passed with `runtime_train_ce_loss_mean=68.989494`. Remote
maddog verification against detached `2fe3d45` measured 20.58s -> 20.25s and
all six required artifacts were byte-identical. A direct attempt to omit the
lambda copies ran at 19.92s but changed the first reduced parameter row, proving
that the destination slots cannot be assumed to retain the seed values; the
resident DtoD copy is required.

NEXT: accumulate the 23 x two-float transition-scalar gradients on device
across microsteps, then scale once and perform one final DtoH. This should
remove the 525 synchronous 8-byte DtoH calls that dominate remaining DtoH API
serialization while preserving the AdamW transition-gradient mean.

## RACE device transition-scalar mean (2026-07-09, seq512 VERIFIED)
The 23 two-float residual/x0-lambda gradients now accumulate into a 184-byte
resident device buffer in RACE multi-microstep runs. Each row uses its own
offset and dedicated launch-argument cells so parameter-reducer state cannot be
clobbered. Finalization scales the device sum once and performs one DtoH into
the existing AdamW transition-gradient buffer. Single-microstep and non-RACE
paths retain the original per-row samples; K-loop re-entry zeros the device
accumulator.

Verification: local seq512 RACE fuse object compiled. Remote maddog verification
against detached `7efa7c5` measured 20.51s -> 20.05s; reduced parameters, x0,
transition scalars, value-stream rows, LM-head mean, and CE mean were all
byte-identical. The 525 synchronous 8-byte DtoH calls were therefore removable,
but their direct wall contribution was ~0.46s rather than the full API-summary
time because they also waited for preceding GPU work.

NEXT PROFILE PRIORITY: copy cleanup is now marginal. Target measured GPU math:
`matmul_transb` (~2.6s), `attention_scores_f32` (~2.3s), and
`attention_value_f32` (~1.1s), while preserving nanochat seq/context dimensions
and the handwritten PTX-only constraint.

## Tiled attention kernels (2026-07-09, seq512 VERIFIED — biggest GPU-math win)
`attention_scores_f32` ran one thread per score element in **32-thread blocks**
with K loads strided by `head_count*head_dim` (uncoalesced), at ~0.3% of f32
peak. Two hand-written PTX kernels replace it on the hot paths:

- `attention_scores_f32_tiled`: 32x32 score tiles, 256-thread blocks,
  grid `(ceil(rows/32), ceil(rows/32), head_count)`. Q and K^T stage through
  shared memory (K padded to 33 floats/row to kill bank conflicts), so global
  loads are coalesced and each K row is reused across 32 queries. Tiles that the
  causal or left-window mask fully covers skip the dot product and just store
  -inf. The head_dim accumulation order is unchanged, so it is bit-exact.
- `attention_value_f32_tiled`: 16-row x 64-dim output tiles, 256-thread blocks,
  grid `(ceil(head_dim/64), ceil(rows/16), head_count)`, V and Probs staged in
  shared memory. Takes `WindowLeft` (which the naive kernel does not) and skips
  whole 32-token chunks the mask has zeroed: softmax feeds -inf through
  `ex2.approx.f32`, which returns exactly +0.0, and `fma(+0.0, v, acc)` leaves a
  nonzero acc untouched. The one value this cannot reproduce is a -0.0
  accumulator, which needs every in-window V element of a column to be exactly
  -0.0.

Standalone benchmark (`tests/bench_attention.asm`, RTX 4080, seq512 geometry
rows=512 heads=12 head_dim=64, per launch):
  scores naive 577us -> tiled 60.6us (9.5x) at window=512
  scores naive 261us -> tiled 39.3us (6.6x) at window=128
  value  naive 217us -> tiled 101us (2.1x) at window=512, 44.3us (4.9x) at 128
The SSSL window pattern gives 18 of 24 layers the 128-token window.

Wired into the three hot launch sites only — `RUN_FORWARD_SCORE`,
`RUN_FORWARD_ATTENTION_VALUE`, and the backward's retained-probs aggregate
(~L13996). The one-time embedding/attention/layer3 pilot launches keep the naive
kernels. No plan-generator change: the tiled grids are computed at the launch
site from `TOKEN_ROWS` / `ROTARY_HEAD_COUNT` / `ROTARY_HEAD_DIM` /
`ATTENTION_WINDOW`, which the plan rows already carry. Not gated on FUSE_RACE —
the kernels are bit-exact, so base mode benefits too.

Verification: `bash build/build_test_attention_tiled.sh` (new; rows=37 heads=3
head_dim=40 window=13, so partial tiles, partial head_dim chunks, causal-masked
tiles and window-masked tiles all run) shows naive == tiled bit-exact and both
match a numpy reference. Local non-RACE
`bash build/build_test_d24_runtime_plan_skeleton.sh` passed with unchanged
`runtime_train_ce_loss_mean=68.989494` (artifact deleted first), and
`bash build/build_test_all_ptx.sh` passed. Remote maddog verifier applied the
candidate to a detached `e3863e5` worktree, seq512 RACE standalone runtime on
`CUDA_VISIBLE_DEVICES=1`: baseline 19.85s vs candidate 16.61s, all six required
artifacts byte-identical. Marker: `ATTENTION_TILED_SEQ512_VERIFIED`.

This is the O(seq^2) term, so the win grows with sequence length — it matters
more at nanochat's real context than the 3.2s it saves here.

## Fresh nsys on the tiled-attention build (2026-07-09, seq512 RACE standalone)
GPU kernels ~8.06s of the step; API `cuMemFree_v2` 6.00s/1,784 calls is a
blocking sync point, not real free cost. Kernel ranking after the attention
slice: `matmul_transb` 2.634s/3,371 (32.7%), `matmul_transb_mma_tiled` 1.039s/
23,083, `f32_to_bf16` 0.770s/59,511(!), `attention_value_backward_probs_f32`
0.663s/557 (1.19ms each), `attention_value_f32_tiled` 0.497s/4,491,
`interlayer_blend_scalar_backward_f32` 0.419s/533,
`matmul_transb_backward_a` 0.267s/24 (11.1ms each, LM head),
`attention_scores_f32_tiled` 0.244s/3,934. Confirms the attention slice:
scores 2.29 -> 0.244s, value 1.09 -> 0.497s.

## matmul_transb 64x64 register blocking (2026-07-09, seq512 VERIFIED)
`matmul_transb` was already smem-tiled, but at 16x16 with one output per thread:
2 shared loads per fma, so ~5% of f32 peak. `matmul_transb_tiled64` keeps the
16x16 thread block and gives each thread a 4x4 output micro-tile, so a 256-thread
block covers a 64x64 output tile and the inner loop issues 8 shared loads per 16
fma. Rows are staged as `[64][17]` (pad kills bank conflicts), threads map as
`m = m0 + ty + 16i` / `n = n0 + tx + 16j` so both the B-tile shared reads and the
C stores stay conflict-free/coalesced. Every accumulator still walks k in
strictly increasing order with one fma per step and the k tail is bounded (not
zero-padded), exactly as `matmul_transb` does, so it is bit-exact.

Launch sites need no plan change: grid.x was already `ceil(N/16)` and grid.y
`ceil(TOKEN_ROWS/16)`, and `ceil(ceil(x/16)/4) == ceil(x/64)`, so each grid dim
just takes one more divide-by-4. 19 uniform sites + the LM-head site were
rewritten; the 3 one-time embedding pilots and the single-row decode site keep
the naive kernel.

Standalone (`build/build_test_matmul_tiled64.sh`, RTX 4080): 512x1536x1536
994us -> 297us per launch (3.34x), bit-exact on M=37 K=70 N=45 (off every tile
boundary, short final k chunk) and both match numpy.

Verification: local non-RACE `bash build/build_test_d24_runtime_plan_skeleton.sh`
passed with unchanged `runtime_train_ce_loss_mean=68.989494`. maddog seq512 RACE
standalone runtime vs `b04794a`: 16.78s -> 14.24s, all six artifacts
byte-identical. Marker: `MATMUL64_SEQ512_VERIFIED`.

## Full 2048-token context unblocked (2026-07-09)
The `.bss` growth that capped the linkable sequence length was almost entirely
six diagnostic buffers. Measured by diffing per-symbol sizes between the 2-row
and 512-row objects: total growth 1,216,536 B per token row, of which
`backward_all_mlp_proj_samples` is 589,824 and `backward_all_{q,k,v,output}_samples`
are 147,456 each — 1,179,648 of the 1,216,536. `FUSE_RACE` already gated every
store and file write of them (the buffer arrives as macro parameter `%8`, which
only expands inside `%ifndef FUSE_RACE`), so gating the declarations too costs
nothing. The seq2048 RACE object links at 631MB (.data 392MB + .bss 240MB),
against the +-2GB `R_X86_64_32S` range.

New profile `nanochat_d24_speedrun_seq2048` (`bounded_token_rows=2048`). Note
that `seq_len` was ALWAYS 2048 — `bounded_token_rows` is what the runtime
actually processes. So at seq512 the SSSL windows (512 short / 2048 long) both
exceed the row count and **every layer is effectively full-causal**; only at
seq2048 does the window mask bite (18 layers at 512, 6 at 2048), which is where
the attention tile-skip earns its keep.

Two bugs surfaced on the way, both in dead diagnostic code that RACE was already
meant to remove but had left in the "31 ungated DtoH sites" pile:
- The embedding pilot's score probe copies `heads*rows^2*4` = 201MB to the host
  per run purely to XOR it into `summary_buf`.
- The pilot's `attention_value_f32` writes `d_ptrs[attn_output_slot]`, which
  holds no valid allocation at 2048 rows. `compute-sanitizer --tool memcheck` on
  maddog named it exactly: "Invalid __global__ write of size 4 bytes at
  attention_value_f32+0x950 ... Address 0xb4a0a3448 is out of bounds". It
  surfaced only as `cuMemFree failed: 700` at the next blocking call.
So the pilot's whole attention section (alloc scores/probs -> naive kernels ->
checksums -> free) is now skipped under `FUSE_RACE`. Nothing downstream reads it;
the real forward rewrites the slot.

Two further bugs, both real (not diagnostics), both invisible below 512 rows:
- `SMALL_WORKSPACE_ROW_MAX_BYTES` scaled with the BOUNDED token rows through a
  quadratic score term, but the activation workspace plan carries FULL unbounded
  microbatch byte counts (201MB/row, identical across profiles). At 2048 rows the
  threshold landed on exactly 201,326,592, so 53 of 67 workspaces auto-selected
  (9.87GB), blew the 6.44GB residency cap, and the later explicitly-listed
  workspaces — the attention output among them — were silently skipped. Dropping
  the score term is a no-op everywhere else (bounded/seq512/seq2048 all
  auto-select the same 4 tiny buffers).
- The shared `FRONTIER_BF16` "weight" scratch also carries the backward's
  incoming gradient `dC`, largest shape `token_rows * mlp_dim`. Sized `4*dim*dim`,
  it only covers that while `dim >= token_rows`: fine at seq512 (512 <= 1536),
  broken at 2048. Now sized to whichever operand is bigger.

`CUDA_CALL` (asm/cuda.asm) now prints the caller's return address and the stashed
rdi/rsi/rdx on any driver error. `cuMemcpyDtoH failed: 1` named neither the copy
nor its size; the return address maps straight to a source site via `objdump`.
`compute-sanitizer --tool memcheck` on maddog named the two kernel faults exactly
(it is a debugger pointed at the binary — no CUDA source, no nvcc; the PTX-only
rule is now a build gate in `build/build_test_all_ptx.sh`).

**FIRST FULL-CONTEXT STEP (2026-07-09):** `tools/maddog/run_seq2048.sh` on the
A6000 — 65.64s, zero fail lines, all six artifacts written, CE token count 65,536
= 32 x 2048, 2.92GB reduced gradient finite and non-trivial. **998 tok/s** for the
runtime step. seq512 stayed byte-identical throughout (`SEQ512_VERIFIED` against
`2e8f7f1`). See `docs/SCOREBOARD.md`.

**FUSED K-LOOP AT FULL CONTEXT:** at `875b239` K=1 172.0s, K=3 377.97s ->
marginal 102.98s for 65,536 tokens = 636 tok/s, against 371 at seq512. Running
the real context is worth 1.71x on its own, because the optimizer costs the same
per step and now amortizes over 4x the tokens. At `3cff1bc` (tiled dProbs) K=1
148.61s, K=3 329.51s -> marginal **90.45s** = **724 tok/s**, optimizer share ~44%.

## Tiled backward dProbs (2026-07-09, seq512 VERIFIED, -23% at seq2048)
`attention_value_backward_probs_f32` is structurally `attention_scores_f32` with
`d_out` for Q and `V` for K: one thread per element, 32-thread blocks, V loaded
with a `head_count*head_dim` stride, no causal skip. 1,149us per launch at seq512
geometry, and O(seq^2).

`attention_value_backward_probs_f32_tiled` reuses the verified tiled-scores shape
and stores 0 for fully-masked tiles. Its only consumer is `softmax_backward`,
which forms `probs[c] * (d_probs[c] - sum_k probs[k]*d_probs[k])`, and `probs[c]`
is exactly `+0.0` at masked `c`, so nothing downstream can observe the stored
value. Gated on `FUSE_RACE` — the non-RACE build checksums `d_backward_probs`
directly and keeps the naive kernel plus its bit-exact golden.

Standalone (RTX 4080, seq512 geometry): 1,149us -> 63.8us at window=512 (18.0x),
-> 40.5us at window=128 (28.4x). maddog seq512 byte-identity vs `875b239`: 13.79s
-> 13.28s, all six artifacts identical. **seq2048 runtime step 65.64s -> 50.54s
(-23%)** — four times the seq512 payoff, because the kernel is O(seq^2).
LESSON: measuring kernel work at seq512 systematically understates it.

CORRECTION (2026-07-09): an earlier note claimed nanochat's tokens/step advantage
is "most of" what its ~15k tok/s buys. It is not. With `tok/s = f*T/(f*R + O)`,
adding microsteps drives tok/s to `T/R` — exactly the standalone runtime step.
At seq2048 that ceiling is 65,536/50.54 = **1,297 tok/s**, so perfect optimizer
amortization is worth **1.79x** and leaves ~11.6x. The real gap is that our
forward pass runs ONE 2048-token sequence (`M = 2048`) where nanochat runs
`device_batch_size = 16` at once (`M = 32,768`): same FLOPs per token, 16x larger
matmul M, 16x fewer launches. Also: the ~15k figure has one undated source with
no derivation — treat it as a target, not a measurement.

## Batching the forward pass: measured, and it is NOT the win (2026-07-09)
`tests/bench_matmul_batch.asm`, d24 layer shape (K = N = 1536):

| kernel | M | ns/row | TFLOP/s |
|---|---|---|---|
| `matmul_transb_tiled64` (f32) | 2,048 | 517.8 | 9.1 |
| `matmul_transb_tiled64` (f32) | 32,768 | 446.7 | 10.6 |
| `matmul_transb_mma_tiled` (bf16) | 2,048 | 69.4 | 68.0 |
| `matmul_transb_mma_tiled` (bf16) | 32,768 | 55.9 | 84.4 |

Going from our `M = 2048` to nanochat's `M = 32,768` is worth **1.16x / 1.24x
per row**, not 16x — at M = 2048 the grid is already 768 blocks and the GPU is
saturated. And 84.4 TFLOP/s is ~43% of bf16 peak, so the matmul kernel is fine.
One seq2048 step is 287 TFLOP of matmul (6ND, or 383 with recompute); at kernel
speed it would take 4.5s, against 37.55s measured. **The gap is everything around
the matmuls.** Batching is dropped from the plan.

## nsys on the seq2048 runtime step (2026-07-09, at 3cff1bc, 50.54s)
GPU kernels ~32.3s of the step (so ~36% is not GPU work at all). Ranking:
`matmul_transb_mma_tiled` 3.49s/23,083 | `matmul_transb_tiled64` 3.45s/3,368 |
`attention_value_f32_tiled` 3.18s/4,491 | `attention_value_backward_v_f32`
2.84s/557 | `attention_scores_backward_k_f32` 2.75s/557 |
`attention_scores_backward_q_f32` 2.62s/557 | `attention_scores_f32_tiled`
2.51s/3,934 | `softmax` 1.91s/3,936 | `interlayer_blend_scalar_backward_f32`
1.85s/534 | `matmul_transb_backward_b` 1.72s/24 (71.5ms each, LM head).

The three naive backward attention kernels were **25.4% of GPU time** together.

## Tiled backward dQ / dK / dV (2026-07-09, seq512 VERIFIED, -25.7% at seq2048)
Two observations collapse the work. `dQ[row,h,d] = sum_col dScores[h][row][col] *
K[col,h,d]` is exactly `attention_value_f32_tiled`'s shape, so dQ needs no new
kernel — just a rebind. And dK/dV both reduce the FIRST index, so one new kernel
`attention_backward_colreduce_f32_tiled` covers both. Both skip whole 32-row
chunks outside the causal/window band, where the dScores/probs factor is exactly
+0.0. Row accumulation order unchanged -> **fully bit-exact**, so no gate is
needed (unlike dProbs, whose masked outputs differ).

Verified: `build/build_test_attention_tiled.sh` checks dq/dk/dv naive == tiled
bit-exact vs numpy; local non-RACE runtime unchanged; maddog seq512 six artifacts
byte-identical vs `3cff1bc`. **seq2048 runtime step 50.54s -> 37.55s (-25.7%).**

## MEASURED phase split of the seq2048 marginal step (2026-07-09)
`tools/maddog/profile_kloop_phases.sh K=3`, reading step 2 (step 1 carries
optimizer-state init; step 3 carries the 13.9GB checkpoint writeback, PA 64.7s):

| phase | per step | share |
|---|---|---|
| 32 forward/backward passes | ~37.6s | 51% |
| reduce finalize (PF tail) | 11.23s | 15% |
| **resident AdamW** | **20.52s** | **28%** |
| resident Muon + promote | 4.13s | 6% |

This corrects the earlier ">= 49% optimizer" bound (it subtracted a whole
standalone process from the marginal step). Real optimizer = 24.65s = 33%.

**AdamW sub-phase split (FUSE_PROFILE marks R/S/I/U, K=2, seq2048).** The
`adamw_update` itself is **0.029s**. Before the fixes below, per step:

| mark | what | step 1 | step 2 |
|---|---|---|---|
| R | reload the four fresh mean gradients from disk | 0.386s | 0.423s |
| S | assemble the ~2.82GB gradient (host loops + HtoD + DtoH + pwrite) | 7.720s | 6.764s |
| I | ftruncate/close/reopen the multi-GB files, then "resident state init" | 16.300s | 10.892s |
| U | the actual `adamw_update` chunks | 0.029s | 0.029s |

**BUG FOUND + FIXED (9946403): the K-loop was not doing multi-step AdamW.**
`.resident_init` was not guarded by `kloop_step`, so every outer step reseeded the
params from disk AND zeroed `first`/`second` — the moments were thrown away every
step. `kloop_verify` could not catch it: at step 1 both paths start from
`m = v = 0`, so step 1's update matches and step 2's *gradient* is byte-identical,
which is all that harness compares. The divergence is in step 2's *update*. This
is exactly the hole the "REMAINING: the 2-staged golden" note describes, and that
golden is now the most important missing verification in the repo.

**PERF FIXED (9946403):** `.chunk_source_loop` DtoH'd and `pwrite`'d the whole
~2.82GB assembled gradient every step even under `FUSE_ADAMW`, where it is
consumed on-device from `d_adamw_grad` and nothing reads the file. Now emitted on
the final step only, as the runtime already does for its own reduced-gradient
image. Measured: `S` 7.72s -> 4.43s on a non-final step.

**STILL OPEN — and `I` is mislabelled.** Guarding `.resident_init` did NOT move
`I` (10.26s / 11.10s after the fix). So `I`'s span is dominated by what sits
between the `S` and `I` marks, not the init loop:
- `sys_ftruncate` + `close` of the ~2.8GB parameter file and the ~2.82GB gradient
  file, then reopening both, plus `O_TRUNC` on the 13.9GB checkpoint and three
  more stream outputs — every step.
- `.chunk_source_loop` still `pwrite`s the **~2.8GB parameter file** every step.
  With `.resident_init` now skipped on steps >= 2, nothing reads it there, so it
  can be gated the same way.
Next person: put marks around the ftruncate/close block and the parameter pwrite
to separate them, then gate both.

Also of note: of the 2.82GB the host assembles per step, only 365MB is actual
gradient — 2.45GB is zeros written into a buffer that persists and already holds
zeros there (VALUE_STREAM is 6.25% real, X0_EMBEDDING 6.25%, LM_HEAD 100%).

## kloop_verify: the RED was the HARNESS, not the code (2026-07-09)
A first run reported `KLOOP GRAD MISMATCH: 421,065,401 of 729,810,624 floats
differ (57.70%)`. It was ruled out as the AdamW fix by construction (the reduced
gradient is emitted at `test_d24_runtime_plan_skeleton.asm:16211`, `jmp
adamw_fused_entry` at :16304 — step-2's gradient is written BEFORE step-2's
AdamW runs, and step-1's AdamW is unchanged).

Root cause: stage 1 calls `build_test_d24_fuse_runtime_full.sh ... | tail -2 || true`.
That `|| true` is load-bearing — the called script ends by comparing its
checkpoints to standalone-resident goldens computed on a FIXED gradient, which a
K>=2 K-loop (fresh gradient per step) cannot match, so a nonzero exit is EXPECTED.
But it equally swallows a crash. In the failing run, stage 1's `tail -2` showed
only the manifest lines and never reached the script's own markers, while stage 2's
did. Stage 1 had died, `$GRAD` was never rewritten, and `kloop_grad2.bin` was a
**stale prefix-independent `d24_*` file left by an earlier seq2048 run** — same
2,919,242,496-byte size, completely different content. This is precisely the
false-MISMATCH mode the 2026-07-08 note warns about ("always rerun cleanly").

Fixed: `require_fresh()` now asserts every stage's artifact exists AND is newer
than that stage's start, and the tails widened to 6 lines so a crash is visible.

A clean rerun's stage 1 completes and prints `FAIL Muon checkpoint differs` /
`FUSE RUNTIME FULL MISMATCH` — the expected internal K>=2 failure — and notably
its **AdamW checkpoint matched** the standalone resident K=2 golden, consistent
with the moment-carry fix. Stage 6 then printed:

    KLOOP VERIFIED: the K-loop step-2 gradient is byte-identical to the real
    staged step-2 gradient

So the K-loop's forward feedback is green and there is no code regression.

## Stage 8 (the AdamW checkpoint golden) NOW RUNS, and it is RED
First execution hit a path bug: `ADAMW_CHECKPOINT_OUT_BIN` *was* defined, but
`build_test_d24_adamw_optimizer.sh` ends with `mv "$ANEXT" "$ACKPT"` under
`D24_ADAMW_CARRY_STATE=1` — it PROMOTES the carried output. Fixed (bf2c2fd);
nothing was clobbered.

Clean run at `082e52b`:

    [5b] Compare the four AdamW mean gradients (K-loop vs staged step 2)
      OK   d24_frontier_backward_x0_mean_f32.bin
      OK   d24_frontier_backward_all_transition_scalars_mean_f32.bin
      OK   d24_frontier_backward_all_value_stream_samples_mean_f32.bin
      OK   d24_lm_head_weight_grad_mean_f32.bin
    [6/8] KLOOP VERIFIED: step-2 reduced gradient byte-identical
    [8/8] KLOOP ADAMW CHECKPOINT MISMATCH   (cmp: differ: byte 1)

**Every input AdamW consumes is byte-identical on both paths** — the four means
and the reduced gradient. Both checkpoints are 13,893,319,608 bytes and fresh.
So the mismatch is in AdamW's own STATE or UPDATE, not its inputs. That rules out
the forward, the backward, the reduce, the on-device promote and the seed
feedback in one shot.

Also ruled out: the staged golden is sound. The carried path (`%ifdef
ADAMW_CARRIED_CHECKPOINT_BIN`, ~L1090) `sys_pread`s `current_param_offset`,
`current_first_offset` AND `current_second_offset` from ckpt_1 — it really does
carry the moments.

### Region split: all three regions differ from byte 1
Checkpoint layout, read off the chunk plan (`CHUNK_PARAM_OFFSET` 7,
`CHUNK_FIRST_OFFSET` 9, `CHUNK_SECOND_OFFSET` 10): `param [0, 5,536,488,488)`,
`first [5,536,488,488, 11,072,976,976)`, `second [11,072,976,976, 13,893,319,608)`.
Chunk 0's three offsets equal the three region starts, so `param[0]`, `first[0]`
and `second[0]` **are the same element**. First floats:

| region | K-loop | staged | ratio |
|---|---|---|---|
| param | 0.7274833 | 0.73036134 | |
| first (m) | 0.40383452 | 0.23122138 | 1.746 |
| second (v) | 0.012552043 | 0.00630092 | 1.992 |

Schedule (group 0): `lr` 2e-4 -> 4e-4, `b1` 0.8, `b2` 0.96; fields 5/6 are the
precomputed `1-b^t` (0.2 / 0.04 at t=1, 0.36 / 0.0784 at t=2).

Ruled out by code reading (sound):
- **Not a code-path split.** `%ifdef FUSE_KLOOP -> ADAMW_RESIDENT_BLOCK 1`
  (asm ~L57), so stage 1 (`D24_ADAMW_RESIDENT_STEPS=2`) and stage 2 (`=1`) both
  take the resident block. Under `FUSE_KLOOP` the resident step loop runs exactly
  once per entry (`jmp .rows_done`, ~L1584), as intended.
- **The staged golden really carries moments.** Its carried path
  (`%ifdef ADAMW_CARRIED_CHECKPOINT_BIN`, ~L1090) `sys_pread`s
  `current_param_offset`, `current_first_offset` AND `current_second_offset` from
  ckpt_1.

### THE BETAS ARE PER GROUP. Two analyses died on this. Read this first.
`adamw_update` (ptx/kernels.ptx ~L4855) IS textbook: `m <- b1*m + (1-b1)*g`,
`v <- b2*v + (1-b2)*g^2`, stored raw. The checkpoint IS three regions at the chunk
plan's d_state offsets. But **`b1`/`b2` come from
`optimizer_schedule[step][chunk.group]`**, and `CHUNK_GROUP` (chunk plan field 12)
is not 0 for every chunk. **Chunk 0 is group 1: `b2 = 0.995`, not 0.96.** With
group 0's betas a healthy checkpoint looks mathematically impossible and you will
"prove" bugs that do not exist. `tools/check_adamw_moment_invariant.py` reads the
group; use it. Exact invariants, from `m = v = 0`:
  after 1 step   `m^2/v == (1-b1)^2/(1-b2)`
  after 2 steps  `|m| <= sqrt((b1(1-b1))^2/(b2(1-b2)) + (1-b1)^2/(1-b2)) * sqrt(v)`

## RESOLVED: the K-loop's AdamW is CORRECT; stage 8 read the wrong checkpoint
`build_test_d24_fuse_runtime_full.sh` runs the FUSED binary, **stashes** its
checkpoint to `d24_adamw_fusedfull_checkpoint_f32.bin` (L61), and THEN step [6/7]
runs a **standalone resident K-step golden that OVERWRITES `$ACKPT`**. That golden
applies the SAME fixed gradient K times, so at K=2 its moments are `0.36*g2`.
`kloop_verify` stage 1 was copying `$ACKPT`, i.e. the standalone golden — never
the K-loop's checkpoint. Every "26.13x wrong step-1 gradient" reading was that
artifact.

**The K-loop is correct.** Direct probes on the fused K=2 binary (bounded profile,
`FUSE_PROFILE`; chunk 0 of the AdamW plan is sourced from the x0 mean, 3072 real
values):

    GX0STEP 1   GX0BITS 1026545601 (0.04293037)  UPDGRAD 1026545601  M_AT_ENTRY 0
    GX0STEP 2   GX0BITS 1066374635 (1.1217626)   UPDGRAD 1066374635  M_AT_ENTRY 1007463578

`GX0BITS` = the mean reloaded from disk; `UPDGRAD` = what `adamw_update` actually
consumes; `M_AT_ENTRY` = the first moment already resident in `d_state`. All three
are right at both steps: fresh means, correct gradient, and `m = 0.2*g1 =
0.00858607` carried into step 2. Its checkpoint reads `m = 0.23122138`,
`v = 0.00630092` — exactly `0.16*g1 + 0.2*g2` and `b2(1-b2)g1^2 + (1-b2)g2^2`,
matching the staged golden.

So the moment-carry fix (9946403) works, and the K-loop as used by
`bench_d24_kloop.sh` and every seq2048 run is correct. `kloop_verify` now reads
the fused checkpoint from the stash for stages 1 and 2 and restores `$ACKPT` from
it, so the promote and the carried step-2 run use the true fused K=1 state.

Probes retained (all `FUSE_PROFILE`-gated): `tools/maddog/probe_x0_mean_per_step.sh`,
`tools/maddog/probe_ckpt1_order_dependence.sh`,
`tools/check_adamw_moment_invariant.py`.

### The three traps this cost, worth not re-entering
1. **The AdamW betas are per optimizer group.** `b1`/`b2` come from
   `optimizer_schedule[step][chunk.group]`; `CHUNK_GROUP` is not 0 everywhere.
   Chunk 0 is group 1 (`b2 = 0.995`). With group 0's betas a healthy checkpoint
   looks mathematically impossible and you will "prove" bugs that do not exist.
2. **`$ACKPT` is not the fused checkpoint after `fuse_runtime_full` returns.**
   Read the stash.
3. **`|| true` on a stage whose output the next stage consumes** hides both the
   expected K>=2 internal mismatch and a real crash. `require_fresh()` now asserts
   the artifact, not the exit code.

## The forward/backward passes are 86.4% GPU-bound (nsys, 2026-07-10)

Measured from `prof2048b.sqlite` (seq2048), not guessed. Over the kernel span:

| | |
|---|---|
| kernel span | 26.13s |
| GPU busy (merged kernel intervals) | 22.57s (**86.4%**) |
| GPU idle inside the span | 3.56s |

The host-side API totals look alarming and are not:

| API | total | calls | reading |
|---|---|---|---|
| `cuMemFree_v2` | 17.54s | 1,782 | **16.24s of it overlaps a running kernel** — `cuMemFree` is the implicit sync point where the host drains the async launch queue. Only **1.30s** is truly idle. |
| `cuMemcpyHtoD_v2` | 5.64s | 351 | parameter upload, once |
| `cuLaunchKernel` | 0.82s | **161,608** | launch overhead is 3.6% of GPU busy. Not a target. |
| `cuMemAlloc_v2` | 0.33s | 1,853 | |

**This kills three plausible-sounding plans:** a device memory arena to remove
alloc/free churn, batching launches (worth ≤0.8s), and killing `f32_to_bf16`'s
59,511 launches *for launch-overhead reasons* (its GPU time is the real cost, not
its launches). The passes are kernel-bound; make kernels faster.

**The arena is MEASURED dead, not guessed dead.** `tools/maddog/probe_leak_free.sh`
builds the standalone seq2048 step twice, once with `cuda_mem_free` compiled to a
`ret` (`CUDA_LEAK_FREE`). Removing *every* `cuMemFree` -- all 1,782 calls, 18.0s of
host API time -- ran clean (`rc=0`, no OOM) and was **1.7s faster: 40.82s ->
39.11s**. So a caching allocator's entire ceiling is 1.7s on a 40s step, because
`cuMemFree`'s cost is waiting for kernels that have to run anyway; skipping the
free just moves the wait to the next sync. Do not build one.

### Kernel ranking at seq2048 (share of the 22.57s GPU busy)

| kernel | total | share | calls | us/call |
|---|---|---|---|---|
| `matmul_transb_mma_tiled` | 3.11s | 13.8% | 23,083 | 135 |
| `attention_value_f32_tiled` | 2.93s | 13.0% | 5,048 | 581 |
| `matmul_transb_tiled64` | 2.85s | 12.6% | 3,368 | 846 |
| `attention_scores_f32_tiled` | 2.04s | 9.0% | 3,934 | 519 |
| `softmax` | 1.90s | 8.4% | 3,936 | 483 |
| `interlayer_blend_scalar_backward_f32` | 1.72s | 7.6% | 533 | 3,225 |
| `matmul_transb_backward_b` | 1.60s | 7.1% | **24** | **66,563** |
| `f32_to_bf16` | 1.44s | 6.4% | 59,511 | 24 |
| `matmul_transb_backward_a` | 1.22s | 5.4% | **24** | **50,663** |
| `attention_backward_colreduce_f32_tiled` | 0.68s | 3.0% | 1,114 | 609 |

Ranked by *tractable* win, all bit-exact. Items 1 and 2 are DONE (144f41d,
9b1a2b0), both `SEQ512_VERIFIED` byte-identical on all six artifacts:
1. ~~`matmul_transb_backward_a/b`: 2.82s in 48 calls.~~ DONE. Added
   `matmul_transb_backward_a_tiled64` (NN) and `_b_tiled64` (TN) -- neither could
   reuse `matmul_transb_tiled64`, which is NT. 1.22s -> **0.30s** and 1.60s ->
   **0.26s**. Bit-exact because each accumulator still walks the reduction index
   in one ascending fma chain and the tail is bounded, not zero-padded.
2. ~~`interlayer_blend_scalar_backward_f32`: 1.72s at grid = 2 blocks.~~ DONE.
   4x unrolled strided loop (same elements, same order, one fma chain) plus
   predicating block 1's dead `Successor` load and `div.full.f32` off. 1.72s ->
   **0.53s**. A wider grid would be far faster but changes the summation order.
3. ~~`matmul_transb_tiled64`: 2.77s at 10.6 TFLOP/s (27% of f32 peak).~~ DONE
   (092f65d). `matmul_transb_tiled128`: same 256 threads, 8x8 micro-tile over a
   128x128 block tile, so 16 shared loads per 64 fma instead of 8 per 16. 2.77s ->
   **2.01s** of GPU time but **2.57s/step of wall** -- bigger tiles also cut the
   launch tail, GPU idle inside the span 4.83s -> 2.20s. Bit-exact (same k order,
   bounded tail). All 20 sites swapped. NOTE: at seq512 (M=512) the 128-tile grid
   is only 48 blocks on 84 SMs and it is ~1.2s SLOWER per process; if a small-M
   profile ever matters, dispatch on M.
4. **`f32_to_bf16`: 1.44s / 59,511 launches.** THE LAST BIT-EXACT ITEM. Weights are
   constant within a step but re-converted every pass. Converting once per step is
   bit-identical (same rounding). Blocker: `d_frontier_proj_weight_bf16` is a
   single shared scratch that every site overwrites and the layer loop rebinds, so
   a mirror needs per-slot storage for all 24 layers (~0.73GB). Expect ~0.7s. Do it
   for the GPU time, not the launch count.

**After 1 and 2, GPU busy on the standalone step is 22.57s -> 18.94s (-16%)** and
the kernel span 26.13s -> 23.77s. Idle inside the span GREW, 3.56s -> 4.83s: we
are now bumping into the host. The passes are no longer purely kernel-bound.

**Measurement trap that cost a wrong conclusion here.** `bench_d24_kloop.sh`
reports `(t3 - t1) / 2` where t1 ~ 130s and t3 ~ 210s. Machine noise on maddog is
+-5s per run, so a 3-5s/step change is invisible: the LM-head slice made both
walls fall ~9s, and the marginal step read 40.83s -> 41.10s (i.e. "no change").
The same profile script's own wall fell 222.16s -> 205.31s with the per-step
non-pass marks unchanged to 0.001s, so the saving is real and lives in the passes.
**Use `profile_kloop_phases.sh` step-2 marks to attribute a kernel change; the
bench marginal is only for headline numbers, and then only when the change is
large.**

### LANDED: attention_scores_mma (d36ab04)

`attention_scores_f32_tiled` 2.04s / 518us per call -> `attention_scores_mma`
**0.88s / 234us per call** at seq2048 (2.3x). GPU busy 18.22s -> **16.25s**; kernel
span 20.42s -> **18.08s**. The extra Q/K bf16 conversions raised `f32_to_bf16`'s
launch count 59,511 -> 64,378 while its total time stayed 1.43s -- free, as
predicted. Zero errors in the run; only 2 base-mode `attention_scores_f32_tiled`
calls remain.

Evidence of correctness:
- `tests/test_attention_scores_mma.asm`: the causal/window mask agrees **exactly**
  with the f32 kernel (130,560 entries; an entry is -inf in one iff in the other),
  and the finite entries sit at **0.208 of the frontier tolerance budget** (numpy
  allclose, rtol 5e-3 / atol 5e-2), with max abs error 1.10e-2 against a predicted
  bf16 input-rounding scale of 1.35e-2.
- The default bounded gate is still bit-exact (68.989494): base mode falls through
  to the f32 kernel.

**NOT yet done, and I claimed otherwise once — correcting it here.** I have *not*
compared the training CE before and after. `d24_train_ce_loss_mean.bin` is not a
bare f32 array: it is `"D24CELOS"` magic (8B) + count (u64) + rows (u64) + the
value at **byte 24**. Reading `float32[0]` returns the magic reinterpreted
(180.19635), which is identical across every run and proves nothing. Read byte 24.

**Pre-existing red, NOT caused by the attention work.** Any `D24_FRONTIER_BF16`
build at `nanochat_4080_local_gpt2_seq768` fails `check_d24_runtime_plan_skeleton.py`
with `prefix mismatch got=[..., 114, 236912812] ref=[..., 116, 262078636]`.
Reproduced with the attention wiring stashed. Every seq2048/seq512 harness sets
`D24_SKIP_REFERENCE_CHECKS=1`, so **the bf16 frontier path has had no Python
reference gate for some time**; its correctness rests on the seq512
candidate-vs-baseline regression gate plus the standalone kernel tests. Fix this
before the next bf16 slice, or the tolerance story has no end-to-end check.

Remaining in this slice: `attention_value` (2.72s, P@V is NN -- needs the
`matmul_transb_backward_a_tiled64` layout on wmma) and `softmax` (1.84s,
bandwidth-bound; only a flash-style fusion removes it).

### NEXT (user-approved 2026-07-10): attention onto bf16 tensor cores

After the four slices above, attention is **46% of the remaining 18.22s of GPU
busy**: `attention_value_f32_tiled` 2.90s, `attention_scores_f32_tiled` 2.04s,
`softmax` 1.90s, `attention_backward_colreduce_f32_tiled` 0.65s, `softmax_backward`
0.43s, `attention_value_backward_probs_f32_tiled` 0.30s, `attention_score_mask_backward_f32` 0.15s.
The f32 tiled kernels already run at ~18-20 TFLOP/s (~50% of f32 peak) and
`softmax` at ~834 GB/s (bandwidth-bound) — there is nothing left without changing
the arithmetic. Worth ~6s/step.

**De-risked by measurement (`tests/bench_attention_shape.asm`, 4080).** The worry
was that attention's reduction is short (`head_dim = 128`, vs 1536/6144 for the
layer matmuls), so wmma might not pay. It does. At the exact scores shape
2048 x 128 x 2048:

| kernel | ns | vs tiled128 |
|---|---|---|
| `matmul_transb_tiled64` | 114,970 | 0.70x |
| `matmul_transb_tiled128` | 80,985 | 1.00x |
| `matmul_transb_mma_tiled` (bf16) | **21,006** | **3.86x** |

(For contrast, at the layer shape 2048x1536x1536: tiled128 668us, mma 132us = 5.0x.)

Sanity check on the model: 81.0us/head x 12 heads x ~0.5 (causal tile skip) = 486us,
and `attention_scores_f32_tiled` measures 518us/call. The model holds, so bf16
should take scores 2.04s -> ~0.5s and value 2.90s -> ~0.7s (value's reduction is
`rows` = 2048, long, so it should do at least as well). Call it ~3.7s/step.

**The binding design constraint.** `matmul_transb_mma_tiled` already satisfies the
scores contract (M,N % 16 == 0; K % 64 == 0; head_dim 128 and rows 2048 qualify),
so it could run the matmul as-is -- but the scale and the causal/window mask cannot
be a separate elementwise pass. The scores buffer is 2048x2048x4x12 = **201MB**;
one read+write pass over it at ~700GB/s costs ~575us, more than the 252us matmul.
**Scale, mask and tile-skip must be fused into the kernel's store.** So: copy
`matmul_transb_mma_tiled`, add the `-inf` mask + scale at the store and the
masked-tile skip at the top, exactly as `attention_scores_f32_tiled` does today.

Scope:
- `attention_scores` and `attention_value` are per-head matmuls (QK^T is NT,
  P@V is NN). `matmul_transb_mma_tiled` covers NT; the NN shape needs the
  `matmul_transb_backward_a_tiled64` layout on wmma.
- A flash-style fused scores+softmax kills the [rows, rows, heads] f32 probs
  buffer (~200MB of round-trip at seq2048), but online softmax changes the
  summation order, and non-RACE builds checksum that buffer.
- **The six seq512 hashes will change by design.** The gate is a
  candidate-vs-baseline regression gate, not a correctness-vs-f32 gate, so it must
  be re-baselined. Correctness comes from the Python deep checker at tolerance,
  exactly as `D24_FRONTIER_BF16` already does (it floors frontier tolerances to
  rtol 5e-3 / atol 5e-2). Verify at seq768 first, like #18 did.
- Head dim is 64 and `token_rows` 2048, both %16, so wmma applies directly.

NEXT, ranked at seq2048 by measured cost:
1. ~~**BUILD THE 2-STAGED ADAMW GOLDEN.**~~ DONE. `kloop_verify` stages 7/7b/8
   stage a real carried step 2 and compare its checkpoint to the K-loop's.
   Both `KLOOP VERIFIED` and `KLOOP ADAMW VERIFIED` at 0b2c444.
2. **AdamW's per-step file I/O (~17s/step).** PARTIALLY DONE (4651b13): the
   parameter-source pwrite (5.5GB) is skipped after step 1 and the six multi-GB
   outputs are truncated on step 1 only. That targets `S` (6.76s) and `I`
   (10.89s). Remaining: the four mean-gradient files are still written *and* read
   back every step (~516MB each way) even though both buffers live in the same
   process — see the reduce finalize below.
3. **The reduce finalize, 11.23s/step.** Now split by the `m` / `a` marks: `m`
   covers three `scalar_mul` launches + ~516MB DtoH + four `O_TRUNC`+write of the
   mean files; `a` covers the 156-row anchor merge (and the emit on the final
   step). The mean files are the runtime->AdamW handoff, so the fix is a direct
   buffer copy (both `adamw_*_accum` and `x0_grad_in` are globals in the same
   link) plus writing the files on the final step only.
4. **The 32 forward/backward passes, ~37.6s/step.** GPU kernels are ~22.5s of the
   37.55s standalone runtime step, so ~40% of the pass time is not GPU work.
   Remaining kernel items (fresh nsys at 62de263, seq2048):
   `matmul_transb_mma_tiled` 3.11s/23,083 | `attention_value_f32_tiled`
   2.93s/5,048 | `matmul_transb_tiled64` 2.85s/3,368 (f32, 10.6 TFLOP/s) |
   `attention_scores_f32_tiled` 2.04s/3,934 | `softmax` 1.90s/3,936 (at ~834GB/s,
   i.e. bandwidth-bound, leave it) | `interlayer_blend_scalar_backward_f32`
   1.72s/533 | `matmul_transb_backward_b` 1.60s/**24** (66.6ms each) |
   `f32_to_bf16` 1.44s/59,511 | `matmul_transb_backward_a` 1.22s/**24**.
   - `matmul_transb_backward_a/b` (2.82s over 48 LM-head calls) are naive scalar
     f32 with no smem. Register-block them like `matmul_transb_tiled64` — bit-exact,
     proven template. Note dA = dC @ B is an NN matmul and dB = dC^T @ A is a TN
     matmul, so neither can reuse `matmul_transb_tiled64` directly.
   - `interlayer_blend_scalar_backward_f32` launches with **grid = 2 blocks**
     (one per scalar), each strided-looping 3.1M elements with a `div.full.f32`
     per element: 512 threads on an 84-SM GPU. A faster reduction changes the
     summation order, so it CANNOT be bit-exact — needs a tolerance story first.
   - `attention_value_f32_tiled` / `attention_scores_f32_tiled` are already at
     ~18-20 TFLOP/s f32 (~50% of peak). Going faster needs bf16 tensor cores,
     which changes numerics and breaks the byte-identity gate.
5. `f32_to_bf16`'s 59,511 launches — weights are constant within a step but are
   re-converted every pass. A resident bf16 mirror of `d_frontier_source` (1.46GB),
   converted once per step, kills them all.

(`bench_d24_kloop.sh` sends the binary's stdout to /dev/null, so `FUSE_PROFILE`
marks are lost there — use `tools/maddog/profile_kloop_phases.sh`.)

## Campaign position (2026-07-09)
seq512 RACE standalone runtime step (fwd/bwd/reduce, `CUDA_VISIBLE_DEVICES=1`):
19.85s at `e3863e5` -> 16.61s (tiled attention) -> 14.24s (matmul64). -28.3%.

NEXT, in order of measured GPU time on the tiled-attention profile (re-profile
first — matmul_transb should now be ~0.8s):
1. `f32_to_bf16` 0.770s over **59,511 launches**. Weights are constant within a
   step but are re-converted every pass. Convert once per step (the K-loop
   already holds them resident in `d_frontier_source`) -> ~0.75s GPU and ~57K
   launches. This is structural, not a kernel rewrite.
2. `attention_value_backward_probs_f32` 0.663s at 1.19ms/call and the rest of the
   backward attention family (`attention_scores_backward_q/k_f32`,
   `attention_value_backward_v_f32`, ~0.44s) are still naive — the same tiling
   applies.
3. `interlayer_blend_scalar_backward_f32` 0.419s/533 calls at 785us each.
4. `matmul_transb_backward_a/b` 0.51s over just 48 LM-head calls (11.1/10.1ms
   each) — register-block them like `matmul_transb_tiled64`.

## NEXT SLICE MAPPED: backward reload direct-binding (full kernel-level audit done)
The remaining ~567GB/step DtoD is RELOAD_BACKWARD_PARAMETER (dtod from
d_frontier_source into 7 rotating physical buffers, per layer per pass) plus
recompute staging. DEFINITIVE AUDIT (PTX st.global param classification x
launch-site cross-reference, 46 frontier_ptrs kernel uses in the backward
region): only phys=0 and phys=6 are read-only. Slots 1-5 are deliberately
CLOBBERED by activation recompute — the backward recomputes forward
activations INTO the weight buffers after consuming the weights:
  phys=1 <- matmul out (terminal FC pre-activation, ~13117)
  phys=2 <- matmul out (recomputed Q, ~14236/14478) + rotary_qk IN-PLACE (~14292)
  phys=3 <- matmul out (recomputed K, ~14266/14508) + rotary IN-PLACE (~14325)
            + f32_to_bf16 out (~13747) + htod value seeds (12584/13634/14737)
  phys=4 <- attention_value out (~13685) + f32_to_bf16 out (~13203)
  phys=5 <- value_residual V out (12597/13645) + matmul out (13603) + bf16 out (12831)
  phys=7 <- htod (12678)
KEY INSIGHT: the recompute writes are ACTIVATION-sized (rows x dim/mlp_dim,
~12MB max at seq512) while the buffers are WEIGHT-sized (~37MB) — the slots
were reused as scratch to save allocations. THE CLEAN SLICE: (1) allocate
dedicated persistent recompute scratch (~50MB total, RACE-gated), (2) repoint
the recompute WRITE sites and their downstream READS at the new scratch,
(3) then all 7 slots are read-only in backward -> RELOAD_BACKWARD_PARAMETER
becomes a pointer swap (bind frontier_ptrs[slot]/d_ptrs[logical] at
d_frontier_source+checkpoint_off) -> the whole backward reload DtoD class
disappears. Gotcha: in-place rotary on recomputed Q/K stays fine (it targets
the new scratch); the htod value-seed slot (3) needs its seed staged into
scratch, not the bound weight pointer. Verify with the standalone+stub
byte-identity pattern (all six artifacts) before and after.
Write-direction table (kernel -> writing arg): matmul_transb->2, rmsnorm->1,
value_residual_f32->3, relu_squared->1, rotary_qk_rmsnorm->0 (IN PLACE),
softmax->0+1, attention_scores->2, attention_value->2, residual_add->2,
interlayer_blend->4, f32_to_bf16->1, vec_copy->1, scalar_mul->1, *_backward
grads->their dX/dB/dV arg.

## Slice A LANDED + VERIFIED (2026-07-08, commit 40d8432): slot-6 direct bind
RELOAD_BACKWARD_PARAMETER_BIND points frontier_ptrs[6] (value-gate weights,
9.4MB x 2 reloads/layer) at d_frontier_source+checkpoint_off instead of dtod
(~13.8GB/step). Mechanism installed for the bigger slots: frontier_owned_ptrs
(bss, RACE) captured after the 10 ALLOC_FRONTIER_BUFFERs, restored (a) before
each pass's backward loop at the 'w' mark (terminal block reads forward-staged
OWNED buffers) and (b) before generation_cleanup's free loop; the BIND macro
sets d_ptrs[logical]=owned so the terminal forward-staging invariant holds.
SLOT 0 EXCLUDED on purpose: rmsnorm_backward reads frontier_ptrs[0] as an
ACTIVATION input mid-block ("Route dLN2 through RMSNorm", ~13544) before the
next (0,0) reload — slot 0 content is phase-multiplexed via an alias the
static audit can't track; it stays on dtod until the recompute-scratch slice.
Verified: local bounded RACE K=1 loss 68.989494 exact + K=2 exit 0; seq512
stub verifier baseline 6b7e461 (28.47s) vs candidate 40d8432 (28.53s), all
six artifacts byte-identical: RACE_BIND6_SEQ512_VERIFIED. Timing flat as
expected — the win here is the proven mechanism.
NEXT: recompute-scratch slice (slots 1-5, the ~170GB/step reload class):
dedicated persistent RACE-gated activation buffers for the recompute writes
(FC pre-act ~13117->slot1, Q ~14287/14529->slot2 + rotary in-place, K
~14317/14559->slot3 + rotary, attn-value ~13736->slot4 + bf16 ~13254,
value-resid ~12648/13696->slot5 + matmul ~13654 + bf16 ~12882), repoint the
downstream reads, THEN switch the remaining reload sites to BIND. Resolve
slot 0's activation alias while there (likely the same recompute family).
## Recompute-scratch + full reload binding LANDED + VERIFIED (2026-07-09)
Increment 1 (4c3ace9, RACE_RELOC_SEQ512_VERIFIED): BW_ACTn defines relocate
ALL forward/recompute activation traffic off weight buffers 0-5 onto six
dedicated RACE buffers (~36MB; same time-multiplexing, different base) — 17
logical-slot binds + 37 literal consumers repointed, 14 weight reads left.
Byte-identical, timing flat (32.61/32.40s). Gotchas hit: (a) buffers must
alloc with the frontier scratch, BEFORE the first forward binds them (first
attempt alloc'd at backward entry -> pass-1 forward wrote through NULL);
(b) the deterministic loss value makes a stale ce_loss file look like a
pass — delete artifacts and check mtime before trusting it.
Increment 2 (c30bb71, RACE_BINDALL_SEQ512_VERIFIED): all 14 backward reload
sites became pointer binds at d_frontier_source (BIND also rebinds the
logical slot: recompute forward macros read weights through it); terminal
forward staging targets frontier_owned_ptrs[phys] explicitly; the
logical==physical aliasing self-check is RACE-gated. Byte-identical;
runtime-only 35.19 -> 34.30s. LESSON: the ~131GB/step of reload DtoD was
only ~0.3-0.9s of wall — on-device copies run at ~400GB/s; PCIe dtoh and
host loops were the real whales (already killed). The structural win is
that the whole reload/staging class is now pointer arithmetic.

STRUCTURAL NOTE (2026-07-09): recompute_backward_row re-runs the FORWARD
MACROS (RUN_FORWARD_ATTENTION_OUTPUT / RUN_FORWARD_MLP / RUN_FORWARD_
TRANSITION at ~12699-12715) against the reloaded weights, with RELOAD order
depending on backward_replay_mode (proj reloaded after MLP in recompute
mode, before it in complete mode). The slots 1-5 writes therefore flow
through the macro expansions' plan-driven logical-slot indirection, not just
the literal frontier_ptrs sites listed above. The slice must walk each
window WITH the macro expansions (RUN_FORWARD_* read weights via d_ptrs
logical slots, which is why RELOAD's RACE line restores d_ptrs[logical];
under D24_FRONTIER_BF16 they convert weights into the shared FRONTIER_BF16
scratch, not in place). Do it one slot at a time, slot 5 (proj, 37.7MB,
2 reloads/layer) first, byte-identity verify each increment with the
/tmp/verify_bind6.sh pattern (swap SHAs + tag).
