"""Structural invariants on an AdamW checkpoint, independent of any golden.

adamw_update (ptx/kernels.ptx) is textbook:
    m <- b1*m + (1-b1)*g
    v <- b2*v + (1-b2)*g^2
Starting from m = v = 0:
  after 1 step:  m = (1-b1)g,  v = (1-b2)g^2   ->  m^2 / v == (1-b1)^2/(1-b2)
  after 2 steps: |m| <= sqrt( (b1(1-b1))^2/(b2(1-b2)) + (1-b1)^2/(1-b2) ) * sqrt(v)

Checkpoint layout (from the writeback: pwrite at current_{param,first,second}_offset)
is three regions at the chunk plan's d_state offsets.
"""
import sys, numpy as np

ckpt, steps = sys.argv[1], int(sys.argv[2])
plan = sys.argv[3] if len(sys.argv) > 3 else "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_chunk_plan_i64.bin"
b1, b2 = 0.8, 0.96

a = np.fromfile(plan, dtype=np.int64).reshape(-1, 13)
VC, PO, FO, SO = 6, 7, 9, 10
c = a[0]                      # chunk 0: param/first/second offsets start each region
n = min(int(c[VC]), 1 << 20)  # sample the head of chunk 0

def region(off):
    return np.fromfile(ckpt, dtype=np.float32, count=n, offset=int(off))

p, m, v = region(c[PO]), region(c[FO]), region(c[SO])
live = v > 0
print(f"{ckpt}: sampled {n:,} elements of chunk 0; {live.sum():,} have v > 0")
if not live.any():
    print("all v == 0; nothing to check"); sys.exit(0)

m, v = m[live], v[live]
if steps == 1:
    want = (1 - b1) ** 2 / (1 - b2)          # == 1.0 for b1=0.8, b2=0.96
    got = m * m / v
    bad = np.abs(got - want) > 1e-3 * want
    print(f"1-step invariant m^2/v == {want:.6f}: max |ratio| = {got.max():.6f}, "
          f"violations {int(bad.sum()):,}/{live.sum():,}")
    sys.exit(1 if bad.any() else 0)

k = np.sqrt((b1 * (1 - b1)) ** 2 / (b2 * (1 - b2)) + (1 - b1) ** 2 / (1 - b2))
ratio = np.abs(m) / np.sqrt(v)
bad = ratio > k * (1 + 1e-3)
print(f"2-step bound |m| <= {k:.6f}*sqrt(v): max ratio = {ratio.max():.6f}, "
      f"violations {int(bad.sum()):,}/{live.sum():,}")
sys.exit(1 if bad.any() else 0)
