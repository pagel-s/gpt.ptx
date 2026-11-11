"""Structural invariants on an AdamW checkpoint. No golden required.

adamw_update (ptx/kernels.ptx) is textbook:
    m <- b1*m + (1-b1)*g
    v <- b2*v + (1-b2)*g^2
Starting from m = v = 0, that forces, exactly:
    after 1 step:  m^2 / v == (1-b1)^2 / (1-b2)
    after 2 steps: |m| <= sqrt( (b1*(1-b1))^2/(b2*(1-b2)) + (1-b1)^2/(1-b2) ) * sqrt(v)

Checkpoint layout: three regions at the chunk plan's d_state offsets (the
writeback pwrites at current_{param,first,second}_offset).

CRITICAL: the betas are PER OPTIMIZER GROUP, not global. Chunk 0 is group 1
(b2 = 0.995), not group 0 (b2 = 0.96). Using group 0's betas everywhere makes a
perfectly healthy checkpoint look mathematically impossible. That mistake cost
real time on 2026-07-09.

    python tools/check_adamw_moment_invariant.py <checkpoint> <steps> [plan] [schedule]
"""

import sys

import numpy as np

ckpt = sys.argv[1]
steps = int(sys.argv[2])
prefix = "tests/benchmark_schedule/nanochat_d24_speedrun"
plan_path = sys.argv[3] if len(sys.argv) > 3 else f"{prefix}_adamw_chunk_plan_i64.bin"
sched_path = sys.argv[4] if len(sys.argv) > 4 else f"{prefix}_optimizer_schedule_f32.bin"

plan = np.fromfile(plan_path, dtype=np.int64).reshape(-1, 13)
VC, FO, SO, GRP = 6, 9, 10, 12
sched = np.fromfile(sched_path, dtype=np.float32).reshape(-1, 10, 7)

SAMPLE = 1 << 20
failures = 0
for ci in range(len(plan)):
    c = plan[ci]
    n = min(int(c[VC]), SAMPLE)
    _, b1, b2 = (float(x) for x in sched[0, int(c[GRP])][:3])
    m = np.fromfile(ckpt, dtype=np.float32, count=n, offset=int(c[FO]))
    v = np.fromfile(ckpt, dtype=np.float32, count=n, offset=int(c[SO]))
    live = v > 0
    if not live.any():
        continue
    m = m[live].astype(np.float64)
    v = v[live].astype(np.float64)

    if steps == 1:
        want = (1 - b1) ** 2 / (1 - b2)
        got = m * m / v
        bad = np.abs(got - want) > 1e-4 * want
        detail = f"m^2/v == {want:.6f}, observed [{got.min():.6f}, {got.max():.6f}]"
    else:
        k = np.sqrt((b1 * (1 - b1)) ** 2 / (b2 * (1 - b2)) + (1 - b1) ** 2 / (1 - b2))
        got = np.abs(m) / np.sqrt(v)
        bad = got > k * (1 + 1e-4)
        detail = f"|m|/sqrt(v) <= {k:.6f}, observed max {got.max():.6f}"

    if bad.any():
        failures += 1
    if bad.any() or ci < 3:
        print(f"{'FAIL' if bad.any() else 'OK  '} chunk {ci:>2} group {int(c[GRP])} "
              f"(b1={b1:.3f} b2={b2:.4f}) {int(live.sum()):,} live: {detail}")

print(f"\n{steps}-step invariant: {failures} chunk(s) violated")
sys.exit(1 if failures else 0)
