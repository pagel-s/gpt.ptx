# Scoreboard

Throughput of the handwritten PTX/assembly d24 trainer, against the target:
match nanochat's setup (depth 24, dim 1536, **2048-token context**) and beat its
speed with nothing but hand-authored kernels.

All numbers are single-GPU on maddog `CUDA_VISIBLE_DEVICES=1` (RTX A6000) unless
noted. Earlier campaign numbers were taken on `CUDA_VISIBLE_DEVICES=0` (RTX 6000
Ada) and are marked; **do not compare across devices**.

## The gap

| | tokens/step | step time | tok/s |
|---|---|---|---|
| nanochat equivalent, this class of GPU | 1,048,576 | — | **~15,000** |
| us, seq512, fused K-loop marginal step | 16,384 | 44.13s | **371** |

~40x to go. The campaign has taken the marginal step from ~334s to 44.13s.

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
| 2e8f7f1 | seq512 | A6000 | **44.13s** | **371** | tiled attention + matmul64 |

## Standalone runtime step (forward -> backward -> in-runtime reduce)

Measured by `tools/maddog/verify_seq512.sh`, which links the runtime against a
stub that exits at the optimizer handoff. No optimizer, no checkpoint writeback.
This is the cleanest signal for kernel work; all on A6000.

| commit | step | delta | what landed |
|---|---|---|---|
| e3863e5 | 19.85s | — | device transition-scalar means |
| b04794a | 16.61s | -16.3% | tiled attention kernels |
| 74cfe43 | **14.24s** | -14.3% | 64x64 register-blocked matmul_transb |

Cumulative -28.3%.

## Where the seq512 marginal step goes

Marginal 44.13s, of which the runtime (fwd/bwd/reduce over 32 microsteps) is
14.24s. **The other ~30s is the resident AdamW + Muon + promote phases**, and it
is now the largest single item in the step — bigger than all the forward and
backward math combined. (The 2.9GB emit is not in it; the K-loop skips that on
every step but the last.) Needs a fresh `FUSE_PROFILE` P&lt;F|A|M&gt; split before
attacking; the last one, from when F was 284s, put AdamW at ~20-26s and
Muon+promote at ~4s, which would account for essentially all of the 30s.

The optimizer cost is per-step and independent of tokens/step, and nanochat pays
it over 64x more tokens. So raising tokens/step is worth as much as any kernel:
seq512 -> seq2048 alone quadruples tokens/step against an unchanged optimizer
cost.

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
| nanochat_d24_speedrun_seq2048 | 2048 | **yes** — 18 layers at 512, 6 at 2048 | parity profile |

At seq2048 the SSSL window pattern finally bites, so the causal/window tile skip
in `attention_scores_f32_tiled` and `attention_value_f32_tiled` does real work
(at seq512 every layer is effectively full-causal).

## Rules of the campaign

- Every kernel is hand-written PTX. No nvcc, no cuBLAS, no libraries.
- Every optimization is gated on byte-identity of the six handoff artifacts
  (`tools/maddog/verify_seq512.sh`), not on tolerance.
- Non-RACE builds stay bit-exact: `runtime_train_ce_loss_mean=68.989494`.
