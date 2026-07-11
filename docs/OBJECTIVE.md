# Objective & Plan

## Objective

**Beat nanochat's d24 on its own benchmark — fixed data, fixed target quality,
faster on the same 8×H100 hardware — with a 100% hand-written PTX + x86-64 assembly
trainer. No CUDA C, no cuBLAS/cuDNN, no compilers, no libraries.**

The landscape this sits in (researched, sources in `docs/` history / memory):

- **Reference = nanochat's d24** (Karpathy). The *modern* architecture + recipe:
  Muon + AdamW split, value embeddings, sliding-window (SSSL) attention, RoPE,
  QK-norm, ReLU², per-layer residual scalars, logit softcap. We reproduce it
  **byte-verifiably** so "same quality" is guaranteed, not argued.
- **Method precedent = llm.c** (Karpathy). Hand-written raw C/CUDA GPT-2, no PyTorch;
  it already proved a hand-written trainer beats PyTorch (~7%). We go a **layer
  below** it: llm.c leans on cuBLAS/cuDNN for the heavy GEMMs and targets *old*
  GPT-2; we hand-write **even the matmuls** in PTX, on the *modern* architecture.
- **The bet = the systems layer nanochat hands to PyTorch.** nanochat is optimized
  at the *algorithm/recipe* level and relies on FA3 + `torch.compile` + stock
  kernels. The implementation/kernel layer is open ground. Our edge is whole-step
  fusion + full on-device residency a framework can't express.

## The speedrun rule (what "beat" legally means)

The modded-nanogpt speedrun (whose architecture nanochat adopts) fixes only:
**data + target validation loss + hardware.** Everything else — architecture,
optimizer, precision, systems — is a legal lever. So "beat nanochat" = reach the
same quality on the same data, **faster on identical hardware**, by any method.

## The two orthogonal wins (they multiply)

    total speedup = (faster per step) × (fewer steps to target loss)
                     ── implementation ──   ── architecture / optimizer ──
                     verifiable NOW,          needs real HW + convergence runs
                     byte-exact               (Phase 4+)

We do the implementation win first because it is the unique, provable, untouched
part; architecture/optimizer changes are a legal amplifier bolted on later.

## Verification tiers (what proves each kind of change)

| Change | Quality effect | Proof | When |
|---|---|---|---|
| Implementation (same math, faster) | none | byte-identity (base) / tolerance (bf16) | now |
| Optimizer / hyperparameters | changes convergence | full train-to-target-loss run | Phase 4+ |
| Architecture | changes the model | full train-to-target-loss run | Phase 4+ |

## Plan

**Phase 0 — Correctness (done).** Byte-identical d24 fwd/bwd/optimizer at seq512;
bf16 path verified at tolerance (seq768 deep checker). The "same quality" proof and
the gate every change passes.

**Phase 1 — Kill the launch-bound overhead (in progress; LOCAL while maddog is down).**
The step is ~240k `cuLaunchKernel`/step with ~14.5s/step host-idle — we're *behind*
PyTorch here because `torch.compile` fuses for free and we don't yet.
- Resident bf16 weight mirror (done, fwd+bwd).
- In-kernel activation conversion `_f32a` (forward done; extend to `attention_scores`
  + backward grads).
- Batch/fuse the elementwise kernels (rmsnorm, residual_add, rotary, accum, scalar_mul).
- Target: cut launches ~2–3×, close the host-idle gap. Measured locally by the
  `cuda_report_launches` counter (seq768).

**Phase 2 — Memory + honest measurement (needs maddog).** Free the reduce anchor so
K=5 fits → unbiased `(t5−t3)/2` tok/s; re-measure Phase-1 wins at seq2048.

**Phase 3 — Win at the metal (the hard part).** The GPU-bound core is the GEMMs +
attention. Finish bf16 attention (value + fused softmax); push the hand-written
matmuls toward cuBLAS-level. This is where we must out-engineer cuBLAS/FA3 by hand —
make-or-break.

**Phase 4 — The verdict + architecture amplifier (needs 8×H100).** Run the full d24
to target quality on nanochat's hardware class; compare wall-clock to its
`speedrun.sh` on identical hardware. Only here do tok/s numbers become the verdict
(everything before is a proxy). Once convergence is measurable, architecture /
optimizer changes become legal levers to cut step count on top of the per-step win.

## Named blocker

The final comparison needs **8×H100** (nanochat's benchmark hardware). maddog is a
single A6000/Ada dev *proxy* and is currently down. Phases 1–3 are developable now
(prove correctness + relative wins on the proxy); Phase 4 is gated on hardware we do
not yet have. Optimize **portably** meanwhile — structural wins that carry to the
target, never device-tuning.
