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
| us, seq512, fused K-loop marginal step | 16,384 | 44.13s | 371 |
| us, **seq2048 (full context)**, fused K-loop marginal step | 65,536 | **90.45s** | **724** |

**20.7x to go.** From ~49 tok/s at campaign start to 724: **14.8x**.

Running the real context is worth **1.71x on its own** (371 -> 636 tok/s before
any further kernel work). The optimizer costs the same per step regardless of
tokens, so quadrupling tokens/step amortizes it: its share of the step falls from
~68% at seq512 to ~44% at seq2048. nanochat gets 64x more tokens per step than
seq512 does, which is most of what its 15k tok/s buys.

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
| 3cff1bc | **seq2048** | A6000 | **90.45s** | **724** | tiled backward dProbs |

## Standalone runtime step (forward -> backward -> in-runtime reduce)

Measured by `tools/maddog/verify_seq512.sh`, which links the runtime against a
stub that exits at the optimizer handoff. No optimizer, no checkpoint writeback.
This is the cleanest signal for kernel work; all on A6000.

| commit | seq512 step | seq2048 step | what landed |
|---|---|---|---|
| e3863e5 | 19.85s | — | device transition-scalar means |
| b04794a | 16.61s | — | tiled attention kernels |
| 74cfe43 | 14.24s | — | 64x64 register-blocked matmul_transb |
| 875b239 | 14.23s | 65.64s | full context unblocked (no perf change at seq512) |
| 3cff1bc | **13.28s** | **50.54s** | tiled backward dProbs |

seq512 cumulative -33.1%. The dProbs slice is worth -3.7% at seq512 but **-23%**
at seq2048 — it is O(seq^2), so its value is four times larger at the real
context. Measuring kernel work at seq512 systematically understates it.

## Where the marginal step goes

At HEAD (`3cff1bc`):

| | seq512 | seq2048 |
|---|---|---|
| runtime: forward + backward + reduce (32 microsteps) | 13.28s | 50.54s |
| resident AdamW + Muon + promote | ~30.9s | ~39.9s |
| marginal step | ~44.1s | **90.45s** |
| optimizer share | ~70% | ~44% |

(The 2.9GB reduced-gradient emit is not in the marginal step; the K-loop skips it
on every step but the last.)

The optimizer cost is per-step and independent of tokens/step. That is why
running the real context is worth 1.71x on its own, and why it is now the biggest
single lever left: nanochat pays the same optimizer over 64x more tokens than
seq512 does. Attacking it needs a fresh `FUSE_PROFILE` P&lt;F|A|M&gt; split; the last
one, from when F was 284s, put AdamW at ~20-26s and Muon+promote at ~4s.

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
