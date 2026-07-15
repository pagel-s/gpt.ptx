"""Compare flash-attention output to the f32 reference at the frontier bf16 tolerance."""
import sys
import numpy as np

ROWS, HEADS, HEAD_DIM = 256, 4, 128
RTOL, ATOL = 5e-3, 5e-2

ref = np.fromfile("tests/golden/flash_ref.bin", dtype=np.float32).reshape(ROWS, HEADS, HEAD_DIM)
out = np.fromfile("tests/golden/flash_out.bin", dtype=np.float32).reshape(ROWS, HEADS, HEAD_DIM)

abs_err = np.abs(ref - out)
budget = ATOL + RTOL * np.abs(ref)
print(f"  values           : {ref.size:,}")
print(f"  max abs error    : {abs_err.max():.3e}")
print(f"  mean abs error   : {abs_err.mean():.3e}")
print(f"  worst / budget   : {(abs_err / budget).max():.3f}  (must be < 1)")
if not np.isfinite(out).all():
    sys.exit(f"FAIL: {int((~np.isfinite(out)).sum())} non-finite outputs")
if not np.allclose(out, ref, rtol=RTOL, atol=ATOL):
    sys.exit("FAIL: exceeds frontier tolerance (rtol 5e-3 / atol 5e-2)")
print("flash attention matches the f32 reference within bf16 tolerance.")
