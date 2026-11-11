# SCOREBOARD

## MULTI-GPU DATA-PARALLEL — IPC P2P ALL-REDUCE, CORRECT, 2026-07-18
The DP all-reduce is now hand-written CUDA IPC P2P (cuIpcGetMemHandle -> shm -> peer
cuIpcOpenMemHandle -> cuMemcpyDtoD peer d_reduced -> accum), device-to-device, NO NCCL. New
cuda.asm IPC wrappers (incl. 64-byte by-value CUipcMemHandle marshalling) + standalone
test_ipc_allreduce (verified P2P peer read). CORRECTNESS: Ada DP (GPU0+4) vs Ada single-GPU golden
= **L2 1.13e-5 PASS**. (The scary "14% FAIL" was a RED HERRING -- the golden was A6000, DP ran on
Ada; single-Ada vs A6000-golden is ALSO exactly 0.1426 = the bf16 Ampere-vs-Ada arch diff. ALWAYS
compare same-arch.) Fixed en route: read-write race (split READ->barrier->ACCUM) + missing
cross-device sync (cuda_ctx_sync_force, RACE no-ops the normal one). PERF: NOT yet faster (~15.5s):
the cuMemcpyDtoD runs at ~0.3GB/s (host-fallback) because GPU0-4 PCIe P2P peer access isn't engaging;
on the A6000 NVLink pair (GPU1+2, currently busy) it should be ~0.1s -> then the DP delivers ~2x
(passes already halve). Also PY~5.5s is deferred fwd/bwd compute draining at the first sync (inherent,
not all-reduce overhead). REMAINING: NVLink test / fix PCIe peer-access, overlap all-reduce w/ backward.

## MULTI-GPU DATA-PARALLEL — IN-PROCESS 2-GPU STEP WORKS, 2026-07-17 (2ff0934)
**A real hand-written 2-GPU data-parallel training step, pure asm/PTX, NO NCCL, verified.** The
all-reduce is wired into the fused runtime (D24_DP_WORLD>1, gated so world=1 byte-identical): at
the reduce finalize, dp_allreduce dtoh's each d_reduced row to a MAP_SHARED slot -> sense-reversing
spin barrier -> accumulates every other rank's slot rows into d_reduced -> full-batch mean, before
the optimizer handoff. tools/maddog/dp_run.sh: per-rank builds (masked plan + -DD24_DP_RANK/WORLD,
smoke 27/31 auto-derived), parallel on GPU2(A6000)+GPU4(Ada), host-staged. GATE: in-process
all-reduced d_reduced vs single-GPU golden = **L2 rel 7.16e-5** PASS (== offline 7.7e-5); both
ranks rc=0, AdamW+Muon ran on the combined gradient. (Fixed en route: the finalize emit was written
pre-all-reduce -> first run showed exactly 0.5x golden = one rank's partial; the optimizer was
always correct, re-emit added.) REMAINING: AdamW-mean feeds all-reduce (small; frontier/Muon done),
P2P ring perf + 2-GPU speedup measurement, 4x Ada scale + nanochat benchmark. Per-rank data is
already disjoint+correct (gate proves it) => parallel dataloading works via plan+materialization.
PERF TUNING (2026-07-17): all-reduce bulk-ified (156 row copies -> 1 dtoh+1 htod+1 accum), shm on
/dev/shm (tmpfs), dp_recv resident. CLEAN SPEEDUP # not yet in hand: the D24_REUSE flags that give
fast startup (needed to isolate the step via wall-marginal) BOTH break the DP gradient (gate FAIL);
without REUSE the DP is correct but a ~530s startup regen dominates + K1~=K5 -> wall-marginal
unusable. Clean measurement needs FUSE_PROFILE phase marks (no REUSE) reading passes/all-reduce/
optimizer directly. Theoretical ceiling of this design ~1.4x on 2 GPUs (passes halve, optimizer
DUPLICATED ~35s); bigger wins need P2P ring (cuMemcpyPeer, A6000 NVLink) + ZeRO optimizer sharding.
DIAGNOSED (2026-07-18, FUSE_PROFILE marks PY/PX/PZ, GPU0+4 Ada): compute PARALLELIZES (16 passes/
step vs single-GPU 32, ~13s), barrier-wait PX~=0 (ranks balanced), but the all-reduce is ~15s ALL
host-staged COPIES (PY dtoh ~5s + PZ htod+accum ~9s @ ~0.3-0.5GB/s). cuMemHostRegister the mmap'd
shm did NOT help -- CUDA won't fast-path DMA on a file-backed MAP_SHARED region. => cross-PROCESS
host-staging is fundamentally slow; the fix is CUDA IPC P2P (cuIpcGetMemHandle/OpenMemHandle +
cuMemcpyPeer, device-to-device, no host). That is the next big perf effort; the compute already
parallelizes so the payoff is there once the all-reduce is P2P-fast.

## MULTI-GPU DATA-PARALLEL — compute-correctness GATE PASSED, 2026-07-17 (46cb372)
Both core DP pieces now VERIFIED. (1) inter-process all-reduce primitive (below). (2) DP compute
split: per-rank fused builds (dp_mask_microbatch_plan masks non-owned train rows; build auto-derives
MICRO_SMOKE_ROW=27/31 from the masked plan) each emit a PARTIAL d_reduced over their 16-microstep
subset. GATE (tools/maddog/dp_gate.sh, GPU2): golden(world=1) vs partial0+partial1 -> **L2 rel
7.70e-5** (<1e-4) PASS -> each GPU computes the correct per-rank gradient; the partials sum to the
single-GPU full-batch gradient (7.7e-5 = fp reassociation, not a bug). Fixed en route: masked rows
(SPLIT_ID sentinel) now staged as zeros in gen_d24_microbatch_materialization (was KeyError). NEXT:
wire the all-reduce primitive into the fused d_reduced (:16628) for an in-process 2-GPU step +
AdamW-mean all-reduce -> run + loss-descends + speedup; then P2P ring; then 4x scale + benchmark.

## MULTI-GPU DATA-PARALLEL — inter-process all-reduce primitive LANDED, 2026-07-17 (be066b2)
Goal: hand-written multi-GPU DP + parallel dataloading to beat nanochat per-GPU (full d24 run
= ~6.8 days on 1 A6000; multi-GPU is the wall-clock lever). LANDED + VERIFIED the novel piece:
tests/test_allreduce.asm — N processes (one per GPU) sum a device buffer across processes via a
MAP_SHARED mmap slot array + LOCK-XADD spin barrier (dtoh->host sum->htod), PURE driver API, NO
NCCL. WORLD=2 on GPU2(A6000)+GPU4(Ada) cross-island: both ranks sample[0]=3000 (=world*(world+1)/
2*1000), rc=0. World-generic; WORLD=4 pending 4 free GPUs. NEXT: runtime rank-awareness (run only
this rank's microstep subset + per-rank data) -> file-based byte-exact N-GPU DP (golden) -> wire
all-reduce into the fused d_reduced (:16628) -> P2P ring (NVLink A6000 pair / PCIe Ada quad). See
memory multi-gpu-dp-progress + maddog-gpu-p2p-topology.

## !!! TOK/S CORRECTION 2026-07-18 — the numbers below this line are 16x INFLATED !!!
VERIFIED by decoding the runtime's own CE artifact (d24_train_ce_loss_mean.bin, int64 @offset 16):
the step processes **65,536 tokens, NOT 1,048,576**. device_batch=16 is NOT active — the runtime
bounds each 32,768-token microbatch row to its FIRST 2048 tokens (= device_batch 1); the repo's own
OPEN_TASKS.md:1265 says so. So "1,048,576 tok/step = total_batch" is wrong: the runtime never
processes the db=16 dimension. HONEST: 65,536 tok/step, ~620-2340 tok/s (step-time dependent), **MFU
~3%** (2.7-2.9 TFLOP/s vs 91 peak), vocab HALF nanochat's (32768 vs 65536). The step is ~97% fixed
overhead because the compute is a sliver. The REAL lever is enabling device_batch=16 (GEMMs are 16x
too small), blocked by the seq2048 OOM. NO legit "vs nanochat per-GPU" claim exists yet. See memory
benchmark-truth-2026-07-18. The step-time / phase-map / RATIO findings below are still valid; only
the tok/s and total-batch framing are wrong.

## FRESH SPEED RUN + verified bottleneck map, 2026-07-17 (db=16 seq2048, ONE A6000/GPU2)
Marginal steady step via profile_kloop_phases.sh: wall(K5)=738.22s, wall(K1)=314.13s ->
**S = 106.0s/optimizer-step** (one-time warmup+init W=208s: cold 2.9GB weight + Adam/Muon
state load + PTX JIT). [CORRECTED: 65,536 tok/step, NOT 1,048,576 -> ~618 tok/s, NOT 9,890.]
**9,890 tok/s** [WRONG - see correction above: 16x inflated, used total_batch not actual tokens].
(Old "45.2s=1,449 tok/s" is NOT comparable: fwd+bwd-only, low device_batch,
token count ignored device_batch.)
**RTX 6000 Ada (GPU4, same db=16 seq2048): K5 595.56s, K1 202.67s -> 98.22s/step -> 10,676 tok/s
[WRONG: ~667 tok/s actual].** Modest gain: only the compute-bound passes get the Ada's higher bf16
throughput; the host/optimizer portion doesn't scale with GPU flops.
**PURITY (2026-07-17): binary is pure asm+PTX.** ldd(build/prof_kloop) = libcuda + libc/libm only
(NO libpython/libcublas/libcudnn/libcudart), 0 python strings; run cmd is a bare ELF. gen_*.py runs
OFFLINE at build to emit static plan/schedule/manifest .bin data (config), nothing Python in the loop.
**FULL END-TO-END TRAINING CONVERGES (2026-07-17), K=10 seq2048 db=16 GPU2 A6000, 1409.6s, 0 fails.**
phase4_converge.sh real outer loop (fwd->bwd->reduce->AdamW->Muon->promote->next step reads updated
params). Per-step CE (nats/tok): s1 8.70858, s2 8.70915, s3 8.70905, s4 8.70886, s5 8.70860,
s6 8.70824, s7 8.70779, s8 8.70724, s9 8.70660, s10 8.70586. Steps 5-10 MONOTONIC descent with
ACCELERATING per-step drop (-0.00036 -> -0.00074) = LR-warmup ramping in (s1-4 flat, effective LR~0).
Genuine convergence. Full run = 5,568 steps ~= 6.8 days (A6000) / 6.3 days (6000 Ada).
**GPU-util probe (nvidia-smi dmon) is BIMODAL** -> the step has two regimes:
- ~68s fwd/bwd PASSES at 100% SM = COMPUTE-bound (GEMM near-peak; the pass GEMM
  matmul_transb_mma_tiled_f32a was already ranked near-peak on maddog 2026-07-12). Remaining
  pass slack = the NON-GEMM SM-busy ops: softmax ~2.2s (flash target) + f32 reduces ~1.2s.
- ~38s OPTIMIZER/host window at 0-2% SM = GPU-idle. Per-step decomposition (K=5 phase marks,
  steady = constant across steps 2-4): **Muon+promote (PM) 9.57s/step** (the biggest steady
  optimizer phase; ~4680 tiny Newton-Schulz launches serialized with per-matrix host work ->
  GPU idles between them; NOT launch-count-bound at 3.9us each, it's the per-matrix host
  serialization), grad reduce/assembly (Pa 4.1 + PF 5.4 + Pm 1.7 + PS-pwrite 1.4) ~12.6s,
  adamw_update (PU) 0.036s. The scary AdamW 18.6s + init 11.4s are ONE-TIME (step-5 checkpoint
  / step-1 init) and CANCEL in the marginal.
**Lever reassessment (corrects the stale plan):** resident AdamW AND resident Muon are BOTH
already landed (state persists on-GPU across kloop steps, checkpoint once at end). So "optimizer
resident merge" (#1) is ~90% done; the only remaining #1 win is the on-GPU gradient handoff
(~5s/step, entangled with the host-staged h_reduced_anchor). GEMM (#2) is near-peak (limited
headroom). Biggest single tractable item = Muon's 9.57s host-serialization (a NS-batching
rewrite). softmax->flash (#3) ~2.2s. All remaining levers are modest/hard -- the trainer is
already well-optimized. Sync lever spent (RACE no-ops cuCtxSynchronize).

## db=32 UNLOCKED, 2026-07-17 (commit 5f2a50d)
The db=32 cuMemcpyHtoD 700 crash was a STALE residency guard, not a buffer bug: tier-2 workspace
row-max (1GB) rejected db=32's 1.6GB fc buffer. Added RUNTIME_POLICY tier 3 (3GB row-max, 22GB
cap; asm RUNTIME_POLICY_ROWS 3->4; check_benchmark_schedule max-cap 6GB->22GB). VERIFIED maddog:
db=32 trains to sane CE 8.708 nats/tok, no crash; db=16 byte-unchanged (tier 3 is a no-op for it);
small GPUs still pick tier 2. Tier picker selects largest tier with cap<=free.

## Larger batch (token_rows=4096, 2 seqs/microstep) NOW WORKS, 2026-07-16
`D24_DEVICE_BATCH_SIZE_OVERRIDE=2 D24_BOUNDED_TOKEN_ROWS_OVERRIDE=4096` = 256 microsteps of
one 4096-token (2-sequence) block = the full 1M-token corpus. It was blocked at LINK by the
R_X86_64_32S +-2GB relocation limit (the token_rows-scaled .bss crossed 2GB). Fix (commit
0bf5ced): mmap the 2 RACE-active token_rows-scaled .bss buffers (adamw_x0_grad_accum +
microbatch_frontier_seed_host, ~50MB). Now 4096 LINKS + RUNS + fits GPU (no OOM) + correct
loss (CE 32509 = 2x the 2048 per-microstep 16264). Base byte-exact.
CAVEAT -- it is ~2.4x SLOWER (956s K=1 vs ~400s/step at 2048 for the same 1M tokens):
concatenating 2 sequences makes the O(seq^2) attention O((2*seq)^2) = 2x the attention FLOPs
(correct via masking, but the masked cross-sequence compute is wasted). So it is a larger
batch that WORKS but is not faster -- real speedup needs a batch DIM in attention (separate
seq^2 per sequence), not sequence concatenation. bf16 activations (in progress) helps memory
+ bandwidth but does not fix this attention-FLOP cost.

Earlier note: freeing forward buffers mid-step (bf16 mirrors, attention scratch) was REVERTED
-- at the seq2048 memory ceiling it FRAGMENTS the heap, breaking the subsequent 1.18GB
contiguous AdamW-grad alloc (net-negative; confirms the "cuMemFree is not waste / dont
fragment" memory note).


## bf16 activation STORAGE (memory win) — Slice 1a-full LANDED, 2026-07-16 (commit ca61316)
The activation-workspace plan now carries a per-row dtype. Under `D24_BF16_ACT=1` the
`mlp_act` slot is emitted bf16 (element*2 bytes) — `805MB -> 402MB` at the full micro-token
config (dtype flips 0->2 in the plan; default flag-off plan byte-identical). Two runtime
fixes made it real: the pseudo-offset workspace-alloc guard assumed `element*4` (tripped on
bf16, early-exit) — now gated to size bf16 rows at `element*2`; and the non-RACE MLP
activation checksum probe is skipped under the flag (an f32-sized DtoH would overflow the
halved buffer). The real `cuMemAlloc` already used `byte_count` directly.
VERIFIED locally: flag-off base gate byte-exact (`runtime_train_ce_loss_mean=68.989494`);
flag-on runs clean with the 402MB buffer (EXIT 0) and `d24_train_ce_loss_mean=68.93782806`
— identical to Slice 1a's compute-bf16 value, within tolerance. The mechanism
(`BF16_ACT_SLOTS` in gen_benchmark_schedule.py) makes future slices a one-line plan add;
the remaining kernel work per slice is producer-writes-bf16 + consumer-reads-bf16. NOTE:
`mlp_act` is sized by micro_token_count (32768), so the 402MB saving is large at the full
config but only ~25MB at the seq2048-bounded ceiling — the real ceiling relief is the
attention scores/probs slots (~1.15GB, Slice 4), the next target.


## bf16 ACTIVATIONS VERIFIED ON THE REAL ARCH (maddog seq512), 2026-07-17
Both bf16 activation slices are now validated at real multi-tile scale (NOT the 2-row gate that
"verified" them before -- that was insufficient; a local bounded=256 scare turned out to be a
stale CE file + an invalid 2-row skeleton harness, f32 gave the same garbage). maddog seq512 A/B
(standalone RACE runtime, D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1, GPU2 A6000), D24_BF16_ACT=0 vs 1:
- **mlp_act bf16** (Slice 1a/1a-full): fwd CE 8.77 nats/tok (SANE), reduced-grad L2 6.56% vs f32,
  phase4 K=4 CE trace tracks f32 to ~5 sig figs (4491.19->4490.56 vs ->4490.53) -> trains
  identically. The buffer halving (805MB->402MB) holds.
- **scores bf16 slice** (8 hand-written PTX kernels: producers scores_tiled/mma_f32qk/scalar
  _bf16out, softmax_bf16in, backward softmax_backward_bf16out + mask_backward_bf16 + value_tiled/
  colreduce _bf16in): adds NEGLIGIBLE gradient error (L2 still 6.56%; softmax is robust to bf16
  scores), converges tracking f32. Stage 2 halves d_attention_scores (12.58->6.29MB/layer seq512,
  ~1.6GB at full config; fwd scores + reused bwd dscores both bf16).
Commits ca61316 (mlp halve), 3b81fb8 (8 kernels), ae62114 (scores wiring), f7d06ab (scores halve).
Runners on maddog: verify_bf16act_seq512.sh (A/B), phase4_ab.sh (convergence). LESSON: verify bf16
on maddog seq512, never the 2-row skeleton or a bounded-override (invalid harness).


# Scoreboard

Throughput of the handwritten PTX/assembly d24 trainer, against the target:
match nanochat's setup (depth 24, dim 1536, **2048-token context**) and beat its
speed with nothing but hand-authored kernels.

All numbers are single-GPU on maddog `CUDA_VISIBLE_DEVICES=1` (RTX A6000) unless
noted. Earlier campaign numbers were taken on `CUDA_VISIBLE_DEVICES=0` (RTX 6000
Ada) and are marked; **do not compare across devices**.

## Two metrics — do not mix them

There are two step times in this document and they are not comparable.

- **Marginal step (fused K-loop)** — a complete training step: forward, backward,
  in-runtime reduce, resident AdamW, resident Muon, on-device promote. **This is
  the throughput number.** Everything in "The gap" and the marginal-step table.
- **Standalone runtime step** — forward, backward, in-runtime reduce, and nothing
  else. The binary is linked against a stub that exits at the optimizer handoff.
  It is a clean signal for *kernel* work and nothing more. Quoting it as tok/s
  (e.g. "1,296 tok/s at seq2048") flatters us by the whole optimizer.

> **METRIC CORRECTION, 2026-07-10.** Every `tok/s` below the "marginal step"
> heading was computed as `(t3 - t1)/2` from `bench_d24_kloop.sh`. That formula is
> **biased low** by `W/(K-1)`, where `W` is one-time work the K=1 run's single step
> carries because it is simultaneously the first step (optimizer-state init,
> truncations) and the final step (13.9GB checkpoint writeback, 2.9GB gradient
> emit). Measured by sweeping `KS="1 3 5"`: `W = 13.0s`, agreeing to 0.1s whether
> solved from K=3 or K=5. The unbiased steady-state step is `(t5 - t3)/2`, since
> both walls share startup, step 1 and the writeback.
>
> **UPDATE 2026-07-10: the unbiased steady step is best read from the K=3 phase
> marks, since K=5 now OOMs (see below).** Summing every FUSE_PROFILE mark in step 2
> of `profile_kloop_phases.sh K=3` gives that step's wall directly, with no bias and
> no K=5 needed -- it agreed with `(t5-t3)/2` to within noise when both ran. At HEAD
> that is **45.2s = 1,449 tok/s**. The old `(t3-t1)/2` reported 32.32s = 2,028.
> The historical rows are kept because they were all computed the same way, but `W`
> shrank as the AdamW I/O work landed, so even the *relative* gains they show are
> distorted. Re-measure with `KS="1 3 5"` before quoting any of them.

## Local 4080 launch-folding (2026-07-11, maddog down — payoff pending re-measure)

While maddog is down, the launch-reduction campaign ran on the local RTX 4080 using
the **seq768 deep checker** (`D24_FRONTIER_BF16=1`) as a byte/tolerance gate and its
`LAUNCHES` counter. All per-pass f32_to_bf16 activation/grad conversions in the
frontier training path were folded into the matmuls in-kernel (`_f32a` / `_f32both`
/ `attention_scores_mma_f32qk`):

| slice | seq768 LAUNCHES |
|---|---|
| weight mirror (start of session) | 6751 |
| forward proj/attn-out/fc/mlp-proj f32a | 6474 |
| attention_scores f32qk | 6378 |
| backward_a f32a (×4) | 6306 |
| backward_b f32both: mlp-proj / mlp-fc / attn-out / Q·K·V macro | 6282 / 6258 / 6234 / **6162** |

train_ce 911.827393 unchanged throughout; base bit-exact 68.989494 at every slice.
**Caveat:** seq768 uses rows=2, so its launch count is optimizer-dominated and is a
weak proxy for seq2048 — these folds each delete a *per-token* conversion that
dominates at seq2048 (the 92k `f32_to_bf16`), so the real payoff is larger than the
-589 shown here and is **not measurable until maddog returns**. See
[[the-step-is-launch-bound]].

**GEMM kernel efficiency (4080, `build_test_mma_matmul.sh`, M1024·K768·N3072·200it).**
The core is near peak, so it is NOT a rewrite target:

| kernel | TFLOP/s | vs ~97 peak (FP32-accum) |
|---|---|---|
| `matmul_transb_mma_tiled` (fwd) | 79.0 | ~81% |
| `matmul_transb_mma_backward_b_tiled` | 78.6 | ~81% |
| `matmul_transb_mma_backward_a_tiled` | 62.6 | ~65% |
| `matmul_transb` (f32 SCALAR) | 2.6 | the 30× cliff |

The remaining kernel headroom is the 30× gap where the runtime falls back to the f32
scalar path — moving those to bf16 (where shape %16 / correctness allow) beats tuning
the already-near-peak mma. See memory `gemm-is-near-peak-dont-rewrite`.

**Phase-3 win at the metal: `attention_value_mma` (bf16 wmma probs@V) landed
2026-07-11.** The value aggregation (`attention_value_f32_tiled`, 13.87 GPU-s/K=3 at
seq2048 — the top un-converted GPU-time kernel) now runs as hand-written bf16 wmma
(`.row.row`, in-kernel f32→bf16 convert, window-before chunk skip) on the
`D24_FRONTIER_BF16` forward + backward-recompute value sites. seq768 tolerance
(train_ce 911.827332) + base bit-exact 68.989494. **1:1 kernel swap → no launch
change; this is a GPU-time win, magnitude pending maddog** (WSL2 nsys unreliable;
expect the scores-like 2.3–3.9× kernel speedup). Only `softmax` remains f32 in the
attention block. See memory `bf16-attention-slice-plan`.

## MADDOG MEASUREMENTS 2026-07-12 (native Linux nsys — supersedes the launch-bound story)

Re-measured on maddog after the whole 4080 session. **The launch-bound / sync thesis
was largely a WSL2 mirage** (see memory `the-step-is-launch-bound` correction):
- cuLaunchKernel: **0.56s / 151k calls** — launches are cheap. Cutting launch count
  moved the wall ~0%.
- cuCtxSynchronize: cheap; **sync-skip is only 3.6%** on maddog (not the 10% WSL2 showed).
- Standalone step (fwd→bwd→reduce) is **GPU-bound** (18s GPU busy / 28.6s).
- Steady marginal step (K=2, init excluded) is balanced: ~19s fwd+bwd microsteps,
  ~9.8s reduce/anchor/grad-means, 4.15s Muon+promote, 3.57s gradient pwrite, 0.03s
  adamw update, **0s ftruncate (that was one-time init, not per-step)**.

**seq2048 standalone step (device 1, A6000), real wins measured:**

| build | step | tok/s |
|---|---|---|
| pre-folding baseline (2691bc3) | 29.07s | 2254 |
| + folding + value_mma (HEAD) | 28.62s | 2290 |
| + sync-skip (D24_SKIP_KERNEL_SYNC) | 27.61s | 2373 |
| **+ backward-recompute matmuls bf16 (f32both)** | **26.20s** | **2501** |

The f32both recompute conversion (killing the last hot f32 kernel, `matmul_transb_tiled128`
2.32s) was the biggest single win: **-2.4s / +9% tok/s**, byte/tolerance-verified. The
folding campaign and sync-removal were within noise on native hardware. Lesson:
**profile on the target, attack GPU-bound f32 kernels, not launch count.**

**2026-07-15 — reduce fusion (`scale_accum_f32`).** The per-slice gradient reduce ran
`scalar_mul` (scratch = grad*scale) then `accum_add_div_f32` (dst += scratch/divisor):
5N mem ops + a scratch round-trip + 2 launches/slice. `scale_accum_f32` does
`dst += (grad*scale)/divisor` in one pass (3N, no scratch, 1 launch), byte-identical
(same mul->div->add order). **seq512 six-artifact byte-identity VERIFIED on maddog**
(baseline vs candidate all six sha256 match). Wall delta at seq512 within noise (the
reduce is a small fraction there; scales at seq2048 per the O(seq^2) rule).

## seq2048 memory cleaning — 2026-07-15 (task #2 DONE)

The fused seq2048 step sat at the A6000 ceiling; K>=2 OOM'd nondeterministically. Root
cause was **checkpoint-layout gaps in the resident optimizer buffers**: `d_state` was
allocated to span the on-disk checkpoint FILE layout, which reserves a gradient slot and
a full-second-moment slot the resident optimizer never touches.

- **Muon `d_state` PACKED (LANDED, commit 4aad55a):** 10.50 -> 5.25 GiB (reclaimed 5.44
  GiB of empty gaps). momentum/second shifted down by constants for DEVICE indexing; the
  checkpoint FILE writeback keeps the original offsets. **Muon checkpoint byte-identical**
  (K=1 fused, baseline==packed, sha edef2e45); **seq2048 K=5 now COMPLETES** (wall 261s,
  no OOM) — unblocks the unbiased `(t5-t3)/2` throughput number.
- Earlier same-day: host-staged the reduce anchor (-2.72 GiB device, byte-verified).

- **AdamW `d_state` PACKED (LANDED, commit 1dffb3e):** same artifact, 12.94 -> 7.88 GiB
  (reclaimed 5.06 GiB). Its gaps are INTERNAL (grad offset == param offset -> interleaved
  reserved slots), so a block shift won't work; packed via a generic per-chunk compaction
  (`ADAMW_PACK_OFF`: each region's packed offset = bytes of all chunk regions below it).
  **AdamW checkpoint byte-identical** (K=1 fused, baseline==packed, sha d72dbfb0). File
  writeback + ftruncate keep the checkpoint offsets.

**Combined: both optimizer d_states packed = -10.3 GiB resident (Muon -5.25 + AdamW -5.06),
both byte-verified.** seq2048 is now well off the 48GB ceiling.

- **Muon param DEDUP (LANDED, commit 54663f0):** matrix params were in BOTH Muon `d_state`
  and the runtime `d_frontier_source` (promote-synced). In the FUSE_KLOOP path, Muon's param
  slot now points straight at `d_frontier_source` (in-place cautious update), so `d_state` is
  momentum+factsec only (**−2.53 GiB more**), the promote copy is gone, and there's no dup.
  **Muon checkpoint byte-identical** (K=1 fused, sha edef2e45).

**Total seq2048 memory reclaimed this session: ~15.6 GiB** (anchor host-stage −2.72, Muon
pack −5.25, AdamW pack −5.06, param dedup −2.53). Muon d_state 10.5 -> ~2.53 GiB; AdamW
d_state 12.94 -> 7.88 GiB. seq2048 K=5 fits with large headroom.

**Benchmark point 2026-07-15 (post-memory-work, clean A6000 dev2, K=3):** steady step
~46s (38.4 / 54.4s across the two steady steps; spread is an AdamW-phase stall), = the
prior **45.2s = 1,449 tok/s within noise**. So the ~15.6 GiB reclaim is **speed-neutral**:
the dedup's removed promote copy + reduce-fusion launch cut roughly offset the anchor
host-staging's added ~5.4GB H<->D, and d_state packing is pure allocation size (no compute
change). NOTE: GPU1 was contended by another user's vLLM (15.9GB) that day -- benchmark on
an idle A6000 (dev2 was free) for a clean number.

## Phase 4 — FULL-CORPUS TRAINING (entire corpus per step), 2026-07-16

Faithful training over the ENTIRE corpus per step now works. `D24_DEVICE_BATCH_SIZE_OVERRIDE=1`
makes grad_accum auto-recompute to 64 => **512 microsteps of one full 2048-token sequence =
the whole 1,048,576-token global batch each step** (memory-safe: one sequence at a time,
`token_rows` capped at seq_len; total batch unchanged so the LR schedule holds). Real
Shakespeare, real head + matrix training, real schedule (K=2, clean A6000, ~6 min/step):

    step  CE (full 1M-token sweep)
    0     16264
    1      2631   <- 6x drop, whole corpus

**The blocker was a file-descriptor LEAK**, not the model, and it's now PROPERLY FIXED
(commit ca4ecc4). Root cause: under FUSE_KLOOP the per-microstep gradient IMAGE file was
`sys_open`ed each microstep (12844) but the matching close is once-per-pass -- and the kloop
never even writes it (it reduces on-device via D24_INRUNTIME_REDUCE; PERSIST skips the image
pwrite). So it created a 0-byte file for nothing, leaking ~1 fd/microstep; with CUDA's ~530
base fds that hit the 1024 limit at microstep ~495, where the NEXT `sys_open` failed ->
generic `fail` (no cuda error, which is why it looked opaque). Found with a gated fail-trace
(`FUSE_KLOOP_FAIL_TRACE` -> site=6/backward/microstep 495) + a static open/close audit +
strace (setup clean, max fd 34; leak is loop-only). **Fix: skip the gradient-image open+close
under FUSE_KLOOP** (fd left 0; close guarded so it never sys_close(0)=stdin). **Confirmed: the
full 512-microstep sweep now completes at the DEFAULT 1024 fd limit** (CE 16264, no fail) --
the earlier `ulimit -n` raise in the runner is now redundant belt-and-braces. Full-corpus
procedure: regen with `D24_DEVICE_BATCH_SIZE_OVERRIDE=1` + `D24_DATASET_TOKENS`, then run.

This is faithful full-corpus training on the hardware we have -- every objective met except
the H100-scale verdict run (data, batch, head, matrices, schedule, whole corpus all real).

## Phase 4 — REAL-DATA TRAINING RUN (Shakespeare), 2026-07-16

First training run on REAL language. Dataset plugin `D24_DATASET_TOKENS` (tools/make_dataset.py
tokenizes text; the materialization fills the corpus from it, folded into the 32768 vocab) --
tinyshakespeare, GPT-2 BPE, one global batch (~1M tokens). K=16, real head training +
real schedule, clean A6000:

    step  CE       nats/tok
    0     16209    7.9   (init)
    1      2622    1.3   <- head trains, 6x drop in one step
    5      1800    0.88
    8       660    0.32
    9       184    0.09  <- near-memorization of the 1M-token corpus
    10     1422          <- bounces back up (warmup LR ramps too hot for the memorized
    13     1827             small fixed corpus -> overshoot; a real optimization finding)

**Verdict: the fully hand-written d24 GENUINELY LEARNS REAL LANGUAGE** -- loss drops ~88x
(16209 -> 184) memorizing real Shakespeare; it has the capacity to drive a 1M-token corpus to
near-zero loss. The bounce at step 10+ is expected full-batch dynamics: an aggressive warmup
LR on an already-memorized small fixed corpus overshoots. The fixes are known and NOT model
bugs: (a) more data via the streaming pipeline (so it can't memorize -> no overshoot), (b) LR
tuned for this regime. This is a real "where we are" answer: the trainer + optimizer + real
head/matrix training all work end-to-end on real data on the hardware we have.

Dataset plugin makes swapping datasets trivial: `make_dataset.py in.txt toks_i32.bin` then
`D24_DATASET_TOKENS=toks_i32.bin`. Any tokenizer's int32 dump works.

## Phase 4 — REAL HEAD TRAINING lands, loss drops 14x, 2026-07-15

`FUSE_KLOOP_REAL_HEAD` (commit 80292a8, gated OFF by default) makes the lm_head/wte actually
TRAIN: it seeds the AdamW `d_state.head` from the real init (`lm_head_seed_in`, both head
kinds) instead of the 0.75 fixture, and re-enables the publish so the trained head flows
back to the forward. Result (K=8, real schedule, clean A6000): per-step CE **17835 -> 1253
(14x drop)**, monotone — head + matrices both training. (Earlier the fixture-publish gave
166-nats garbage; this proves the head-seed mapping is correct.) **The head gradient is ALSO already fresh-per-step**: `reload_fresh_grad` (adamw
:1974) `sys_pread`s the runtime's fresh `d24_lm_head_weight_grad_mean_f32.bin` into
`lm_head_grad_in` every outer step, so the 14x drop used real head params + publish +
**fresh-per-step real gradients** — the complete real head training, not a static snapshot.
(A device-buffer variant of the same data was tried and reverted as redundant: identical
trace confirmed both routes carry the same live mean.)

Faithful-training points (2026-07-15): **#3** real warmup schedule is the default (done);
**#4** `bounded_token_rows` env-overridable `D24_BOUNDED_TOKEN_ROWS_OVERRIDE` (done, 4096
regen passes checks); **#1** the kloop already does full-corpus (32-window) accumulation per
step -- fresh data needs a bigger materialized corpus (not a loop bug); **#2b** real head
training (done, above). Remaining for the full verdict: fresh-per-step head grad wire, bigger
corpus, and the train-to-target run on 8xH100-class HW.

## Phase 4 — CONVERGENCE CURVE ACHIEVED, 2026-07-15

The hand-written d24 training loop **provably converges**. K=12 fused kloop (seq2048, clean
A6000), fixture-head publish skipped + `train_ce_loss_sum` reset, warmup skipped (schedule
LR set to the step-100 plateau): per-step CE descends **monotonically and ACCELERATING** —
17835.16, 17836.31, 17832.58, 17827.65, 17821.22, 17813.19, 17803.65, 17792.28, 17778.71,
17762.62, 17744.06, 17722.41 (step deltas grow −3.7 → −21.6). The matrices (Muon, real
`d_frontier_source` params + real reduced gradient) genuinely learn; the descent compounds.
The earlier flat curve was pure **LR warmup** (Muon lr ~7× below plateau at step ≤5), NOT
the frozen head. **This is the Phase-4 "does it converge" proof.** Remaining for FULL
training: real AdamW head params + a runtime→AdamW head-gradient handoff (so the head trains
too, not just the matrices), and a larger/advancing batch (`D24_BOUNDED_TOKEN_ROWS`=2 today).

## Phase 4 (the verdict / convergence) — directional state, 2026-07-15

Attacked on maddog without H100. The fully hand-written d24 forward produces a **sensible
real training loss** (seq2048 step0 = 8.9 nats/token) and the multi-step training LOOP is
wired (`kloop_reenter` re-reads promoted params). But a **clean d24 convergence curve is
blocked**: seq2048 OOMs at K=2 (memory ceiling = task #2); the seq512 kloop hits a
seq-specific re-entry fail-path. So convergence proof on the target context is gated on
task #2. Throughput axis: **1,449 tok/s (one A6000) = 77% of nanochat's ~1,875/H100 on
~6x weaker silicon.** Details in memory `phase4-convergence-state.md`.

## The machine

maddog is **heterogeneous**. `nvidia-smi`:

| GPU | model |
|---|---|
| 0, 3, 4, 5 | RTX 6000 **Ada** |
| **1, 2** | RTX **A6000** (Ampere, GA102) |

**Every number in this file was measured on device 1, an RTX A6000.** Always pass
`CUDA_VISIBLE_DEVICES=1` (or `DEV=1`). `bench_d24_kloop.sh` used to default to
device 0 — an Ada card — which would have silently produced numbers incomparable to
this history; it now defaults to 1 and prints the GPU name it selected.

The A6000's dense bf16 throughput is roughly 6x lower than an H100 SXM's, which is
the basis for the comparison below. An RTX 6000 Ada would be substantially faster,
so do not mix devices across rows.

## The gap

| | tokens/step | step time | tok/s |
|---|---|---|---|
| nanochat d24 speedrun, **8x H100 aggregate** | 1,048,576 | — | ~15,000 [unverified] |
| ...implied **per GPU** (15,000 / 8) | | | ~1,875 |
| us, seq512, fused K-loop marginal step | 16,384 | 44.13s | 371 |
| us, **seq2048 (full context)**, **1x RTX A6000**, steady state | 65,536 | **45.2s** | **1,449** |
| ...as the old biased `(t3-t1)/2` reported it | 65,536 | 32.32s | 2,028 |

Steady step measured from K=3 phase marks (step 2). Over this session's kernel +
data-movement work the step went **51.8s -> 45.2s** (1,265 -> 1,449 tok/s), entirely
in the forward/backward passes (36.1s -> 29.2s); the reduce + optimizer tail (~16s)
is unchanged. **The A6000 is a dev proxy** -- the real target is nanochat's own
hardware class (8x H100). Local numbers track *relative* progress; only structural,
portable wins carry to the target, so we do not device-tune.

**Read the comparison carefully.** nanochat's speedrun is reported on an 8xH100
cluster (owner-reported, 2026-07-10), so the ~15,000 figure is aggregate. Per GPU
that is ~1,875 tok/s on an H100, whose dense bf16 throughput is roughly **6x** an
RTX A6000's. We are at 1,765 tok/s on one A6000. Neither number is a controlled
measurement — the 15,000 traces to a single undated line with no derivation, and
per-GPU throughput in a data-parallel run carries collective overhead we do not
**RETRACTED:** an earlier revision of this file claimed single-GPU throughput
*exceeded* nanochat's implied per-GPU rate (2,017 vs ~1,875). That rested on the
biased `(t3-t1)/2` metric. The corrected steady-state figure is **1,449 tok/s, or
77% of the implied ~1,875 per-GPU rate**, on hardware roughly 6x slower in bf16.
That is still a strong result and it is the strongest thing the data supports.
It is one GPU vs one of eight, the 15,000 is undated and underived, and the two
have never run on the same machine.

Running the real context was worth **1.71x on its own** (371 -> 636 tok/s before
any further kernel work), because the optimizer costs the same per step and now
covers 4x the tokens.

### How much is left in optimizer amortization: 1.96x, and no more

Let R be the per-token part of the step and O the optimizer (constant per step).
Adding microsteps scales tokens and R together, leaving O fixed, so
`tok/s = f*T / (f*R + O)` -> `T/R` as `f -> inf`. That ceiling is exactly the
standalone runtime step. Measured at seq2048, R <= 37.55s and O >= 35.97s:

| tokens/step | step | tok/s |
|---|---|---|
| 65,536 (now) | 73.52s | 891 |
| 1,048,576 (16x, = nanochat's) | 636.8s | 1,647 |
| infinite | — | **1,745** (the ceiling) |

So **perfect optimizer amortization buys 1.96x and stops at ~1,745 tok/s**. It is
the biggest single item in the step (>= 35.97s, ~49%), and worth doing — but it
leaves **~8.6x** to the 15,000 target. It is not "most of" the gap.

### Where the remaining order of magnitude actually is

It is **not** the forward pass batch size, and it is **not** the matmul kernels.
Both were checked (`tests/bench_matmul_batch.asm`, d24 layer shape K = N = 1536):

| kernel | M | ns/row | TFLOP/s |
|---|---|---|---|
| `matmul_transb_tiled64` (f32) | 2,048 | 517.8 | 9.1 |
| `matmul_transb_tiled64` (f32) | 32,768 | 446.7 | 10.6 |
| `matmul_transb_mma_tiled` (bf16) | 2,048 | 69.4 | 68.0 |
| `matmul_transb_mma_tiled` (bf16) | 32,768 | 55.9 | **84.4** |

Going from our `M = 2048` (one sequence) to nanochat's `M = 32,768`
(`device_batch_size = 16`) is worth **1.16x / 1.24x per row**, not 16x. At
`M = 2048` the grid is already 24 x 32 = 768 blocks — the GPU is saturated. And
84.4 TFLOP/s is ~43% of the 4080's bf16 peak, so the kernel itself is fine.

The real accounting: one seq2048 step is 287 TFLOP of matmul (6ND), or 383 with
the backward's forward recompute. Against the 37.55s runtime step that is
7.6-10.2 TFLOP/s — **9-12% of what our own bf16 kernel sustains.** At kernel
speed the step would cost 383/84.4 = 4.5s.

So the gap is everything *around* the matmuls: the f32 kernels still in the hot
path, the attention family, softmax, and ~1/3 of the step that is not GPU work at
all. Optimizer amortization is a 1.96x tailwind on top of that, not the main event.

## Marginal step, fused K-loop (the honest throughput number)

Marginal = `(t[K=3] - t[K=1]) / 2`, which cancels one-time init, the final
checkpoint writeback, and the single ~2.9GB reduced-gradient emit (the K-loop
already skips that emit on every step but the last). So it is forward, backward,
in-runtime reduce, resident AdamW, resident Muon, and the on-device promote.

| commit | profile | device | marginal step | tok/s | note |
|---|---|---|---|---|---|
| campaign start | seq512 | Ada | ~334s | ~49 | |
| 3c789f8 | seq512 | Ada | 71.5s | 229 | RACE trim |
| 3f64bd0 | seq512 | Ada | 51.5s | 318 | reload-bind |
| 2e8f7f1 | seq512 | A6000 | 44.13s | 371 | tiled attention + matmul64 |
| 875b239 | **seq2048** | A6000 | 102.98s | 636 | first full context |
| 3cff1bc | **seq2048** | A6000 | 90.45s | 724 | tiled backward dProbs |
| 62de263 | **seq2048** | A6000 | 73.52s | 891 | tiled backward dQ/dK/dV |
| 9946403 | **seq2048** | A6000 | 65.34s | 1,003 | AdamW: carry moments + drop the per-step 2.8GB emit |
| 4651b13 | **seq2048** | A6000 | 40.83s | 1,605 | AdamW: truncate/rewrite the multi-GB files on step 1 only |
| 9b1a2b0 | **seq2048** | A6000 | 37.13s | 1,765 | register-blocked LM-head backward + 4x-unrolled interlayer blend |
| 092f65d | **seq2048** | A6000 | 32.50s | 2,017 | matmul_transb_tiled128 (8x8 register blocking) |
| d36ab04 | **seq2048** | A6000 | **32.32s** | **2,028** | attention_scores_mma (bf16 wmma, fused scale+mask) |

## Standalone runtime step (forward -> backward -> in-runtime reduce)

Measured by `tools/maddog/verify_seq512.sh` (seq512) and `tools/maddog/run_seq2048.sh`
(seq2048), which link the runtime against a stub that exits at the optimizer
handoff. **Not a training throughput number** — no optimizer, and it is a whole
process, so it also carries context creation, parameter upload, dataloader init
and the one ~2.9GB reduced-gradient emit. Use it to compare kernels, never to
quote tok/s. All on A6000.

| commit | seq512 step | seq2048 step | what landed |
|---|---|---|---|
| e3863e5 | 19.85s | — | device transition-scalar means |
| b04794a | 16.61s | — | tiled attention kernels |
| 74cfe43 | 14.24s | — | 64x64 register-blocked matmul_transb |
| 875b239 | 14.23s | 65.64s | full context unblocked (no perf change at seq512) |
| 3cff1bc | 13.28s | 50.54s | tiled backward dProbs |
| 62de263 | 13.07s | **37.55s** | tiled backward dQ / dK / dV |

seq2048 cumulative **-42.8%** in two slices. Both are O(seq^2), and both are
worth roughly 4x more at the real context than at seq512 (dProbs: -3.7% vs -23%;
dQ/dK/dV: -1.6% vs -25.7%). **Measuring kernel work at seq512 systematically
understates it** — rank targets at seq2048.

## Where the marginal step goes

Measured, not bounded: `tools/maddog/profile_kloop_phases.sh` with `K=3`, reading
step 2. (Step 1 carries optimizer-state init; step 3 carries the 13.9GB checkpoint
writeback and the final-step gradient emit, so its `PA`/`PS` are much larger.)

At `4651b13` (seq2048, K=3, step 2), per-step marks in seconds:

| mark | what it covers | step 2 |
|---|---|---|
| `Pp`/`Pw`/`Pb` x32 | the 32 forward/backward passes | ~35.5 |
| `Pm` | grad means: 3 scalar_mul + ~516MB DtoH + 4 mean-file writes | 1.59 |
| `Pa` | 156-row anchor merge (emit skipped on non-final steps) | 3.06 |
| `PF` | reduce tail / queued-kernel drain | 5.70 |
| `PR` | four grad-mean preads (page cache) | 0.14 |
| `PS` | AdamW chunk source loop | 0.97 |
| `PI` | AdamW ftruncate/close/reopen | **0.00** |
| `PU` | `adamw_update` itself | 0.03 |
| `PA` | AdamW tail | 0.14 |
| `PM` | resident Muon + on-device promote | 4.14 |
| marginal step | | **40.83** |

The 32 forward/backward passes are now **~87%** of the step. Everything else adds
to ~5.3s. Optimizer amortization is spent as a lever; the remaining work is in the
passes themselves.

**`PI` was 10.52s per step before `4651b13`** and is now paid once, on step 1.
`adamw_fused_entry` re-ran on every outer step and each entry `O_TRUNC`d the 5.5GB
parameter source, the 2.8GB gradient, the 13.9GB checkpoint and three multi-GB
stream outputs, then pwrote the whole parameter source back. Under `FUSE_KLOOP`
step 1 truncates and seeds; later steps reuse the extents. `PS` fell from 6.76s to
0.97s for the same reason (the 5.5GB parameter pwrite is step-1 only). Verified:
`kloop_verify` still reports `KLOOP VERIFIED` and `KLOOP ADAMW VERIFIED`.

### The marginal step is noisy; do not attribute a kernel change with it

`bench_d24_kloop.sh` reports `(t3 - t1) / 2`, the difference of two walls around
130s and 210s. Run-to-run noise on maddog is about +-5s, mostly in the K=1 wall
(137.85 / 128.24 / 132.71 across three consecutive builds). A 3-5s/step kernel win
therefore reads as zero: the LM-head slice measured 40.83s -> 41.10s, "no change",
while it had in fact removed 2.26s/step of GPU work.

Three signals that DO resolve it, all agreeing on ~4-5.6s/step for the two kernel
slices together:

| signal | before | after | per step |
|---|---|---|---|
| nsys GPU busy, standalone step | 22.57s | 18.94s | -3.63s |
| `bench_d24_kloop` **K=3 wall** (3 steps, shared init) | 219.51s | 206.98s | -4.18s |
| `profile_kloop_phases` wall (K=3) | 222.16s | 205.31s | -5.62s |

The K=3 wall has fallen monotonically across every kernel slice, while the K=1
wall bounces: 137.85 / 128.24 / 132.71 / 134.26. Trust the K=3 wall.

| build | K=3 wall | GPU busy | kernel span |
|---|---|---|---|
| 4651b13 (pre-kernel) | 219.51s | 22.57s | 26.13s |
| 9b1a2b0 (LM-head + interlayer) | 206.98s | 18.94s | 23.77s |
| 092f65d (+ tiled128) | 199.25s | 18.22s | **20.42s** |

`tiled128` bought 2.57s/step against only 0.76s of GPU busy: bigger tiles also cut
the launch tail, so GPU idle inside the span fell 4.83s -> 2.20s.

### Kernel time no longer converts 1:1 into step time

`attention_scores_mma` (d36ab04) makes its kernel **2.3x faster** -- 518us -> 234us
per call, ~1.1s/step of GPU busy -- and moves the step by only **0.32s** (K=3 wall
199.25s -> 198.30s; marginal 32.50s -> 32.32s, inside the noise band). Once the
launch tail was cut by tiled128, the passes stopped being purely kernel-bound.
Expect the remaining attention work (`attention_value` 2.72s, `softmax` 1.84s) to
return a similar fraction, and re-profile before promising a number.

CAVEAT on the nsys deltas: call counts fell ~4.5% between the `prof_t128` and
`prof_attn` traces (softmax 3,936 -> 3,761), so the raw GPU-busy drop (18.22s ->
16.25s) overstates the win. Normalised it is ~1.1s, which is what the wall agrees
with. Always check the call counts before differencing two traces.

Use the K=3 wall or the step-2 phase marks. Quote the marginal step only for the
headline, and only when the change is large.

### Superseded (pre-4651b13) split, kept for the record

| phase | seq2048, per step | share |
|---|---|---|
| 32 forward/backward passes | ~37.6s | 51% |
| reduce finalize (`PF`, the tail after the last pass) | 11.23s | 15% |
| **resident AdamW** | **20.52s** | **28%** |
| resident Muon + on-device promote | 4.13s | 6% |
| marginal step | **73.52s** | |

Raw per-step marks (K=3): `F 9.90 / A 23.85 / M 6.21`, `F 11.23 / A 20.52 / M
4.13`, `F 10.41 / A 64.72 / M 4.15`.

This **corrects** the earlier "optimizer >= 49%" bound, which wrongly subtracted a
whole standalone process from the marginal step. The real optimizer (AdamW + Muon)
is 24.65s = 33%, so the 1,745 tok/s amortization ceiling above is optimistic and
should be re-derived from this split.

**AdamW's 20.52s per step is not the update.** The update is 89 chunks of
`cuMemcpyDtoD` plus one `adamw_update` launch each, entirely on device. The cost
is `.chunk_source_loop` in `tests/test_d24_adamw_optimizer.asm` (~L631): it
re-assembles the ~2.8GB gradient **every step** with host element-by-element loops
(`mov [h_grad + rdx*4], eax`) followed by HtoD, after re-`pread`ing the four fresh
mean-gradient files from disk (`reload_fresh_grad`). The `kloop_step == 1` guard
at L618 only skips the *allocation* of `d_adamw_grad`, not the assembly. Only the
four mean sources change between steps; the fixture/zero/seed chunks are
step-invariant and are rebuilt regardless.

And `PF` at 11.23s — the reduce finalize alone, after the last pass — is the
second-biggest single item and has never been looked at.


## Context length (parity)

nanochat d24 trains at `seq_len = 2048`. Until 2026-07-09 the runtime could not
link wider than ~512 token rows: `.bss` grew 1.22MB per token row and 2048 rows
blew the +-2GB `R_X86_64_32S` relocation range.

Root cause found: six `backward_all_*_samples` diagnostic buffers were 1.18MB of
that 1.22MB, and `FUSE_RACE` already gated every store and file write of them.
Gating the declarations too, the seq2048 RACE object links at 631MB
(.data 392MB + .bss 240MB).

| profile | token_rows | windows active | status |
|---|---|---|---|
| nanochat_d24_speedrun | 2 | no (rows < window) | bit-exact verification vehicle |
| nanochat_d24_speedrun_seq512 | 512 | no (rows <= 512 window) | mid-width throughput |
| nanochat_d24_speedrun_seq2048 | 2048 | **yes** — 18 layers at 512, 6 at 2048 | **runs**, 65.64s/step |

At seq2048 the SSSL window pattern finally bites, so the causal/window tile skip
in `attention_scores_f32_tiled` and `attention_value_f32_tiled` does real work
(at seq512 every layer is effectively full-causal).

First full-context step (2026-07-09, `tools/maddog/run_seq2048.sh`, A6000):
65.64s, zero fail lines, all six handoff artifacts written. CE header carries
token count 65,536 = 32 microsteps x 2048, and the 2.92GB reduced gradient is
finite and non-trivial across all 729,810,624 parameters.

Getting there took three real bugs, all of which only bite at token_rows > 512
and none of which the seq512 or bounded gates could ever have caught:
1. The embedding pilot's diagnostic attention section copied `heads*rows^2*4`
   (201MB) to the host and wrote a workspace slot that holds no allocation at
   2048 rows. Skipped under RACE.
2. `SMALL_WORKSPACE_ROW_MAX_BYTES` scaled with bounded rows via a quadratic score
   term, but the activation plan carries FULL unbounded byte counts. At 2048 the
   threshold landed on exactly 201,326,592, sweeping 53 of 67 workspaces into
   auto-select (9.87GB), blowing the 6.44GB residency cap, and silently skipping
   the later explicitly-listed workspaces.
3. The shared `FRONTIER_BF16` weight scratch also carries the backward's `dC`
   (`token_rows * mlp_dim`), but was sized `4*dim*dim` — correct only while
   `dim >= token_rows`. `compute-sanitizer` found 28,033 invalid writes in
   `f32_to_bf16`.

All three fixes are no-ops at bounded(2) and seq512, and the seq512 six-artifact
byte-identity check confirms it (`SEQ512_VERIFIED` vs `2e8f7f1`).

## Rules of the campaign

- Every kernel is hand-written PTX. No nvcc, no cuBLAS, no libraries.
- Every optimization is gated on byte-identity of the six handoff artifacts
  (`tools/maddog/verify_seq512.sh`), not on tolerance.
- Non-RACE builds stay bit-exact: `runtime_train_ce_loss_mean=68.989494`.

## bf16 probs slice REJECTED by the gate (2026-07-17)
Storing d_attention_probs (softmax output) bf16 was implemented (softmax_out_bf16 2-pass +
attention_value_mma_bf16probs + softmax_backward_bf16probs) and verified on maddog seq512 A/B:
reduced-gradient L2 diff jumped 6.56% (mlp_act+scores) -> 15.07% -- softmax probabilities in bf16
lose too much precision. For a 100MB saving that is worthless at seq2048 (peak ~24GB, ~24GB free).
Reverted (e5a5172). bf16 activation scope stops at mlp_act + scores (the verified sweet spot,
6.56% gradient, converges tracking f32). LESSON: bf16 the pre-softmax scores, NOT the post-softmax
probs; and don't spend precision on memory that isn't scarce.
