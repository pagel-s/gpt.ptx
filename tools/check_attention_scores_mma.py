"""The mask must match exactly; the finite entries only to the frontier bf16 tolerance.

The tolerance is the same one check_d24_runtime_plan_skeleton.py floors every
frontier comparison to under D24_FRONTIER_BF16: numpy's allclose criterion,
|a - b| <= atol + rtol * |b|, with rtol 5e-3 and atol 5e-2. A bare max-relative
error is meaningless here because a dot of two random unit-normal vectors passes
arbitrarily close to zero.
"""
import sys
import numpy as np

ROWS, HEADS, HEAD_DIM = 256, 4, 128
RTOL, ATOL = 5e-3, 5e-2

ref = np.fromfile("tests/golden/attn_mma_ref.bin", dtype=np.float32).reshape(HEADS, ROWS, ROWS)
out = np.fromfile("tests/golden/attn_mma_out.bin", dtype=np.float32).reshape(HEADS, ROWS, ROWS)

ref_masked, out_masked = np.isneginf(ref), np.isneginf(out)
if not np.array_equal(ref_masked, out_masked):
    n = int((ref_masked != out_masked).sum())
    sys.exit(f"FAIL: mask differs at {n} of {ref.size} entries")

expected = HEADS * ROWS * (ROWS - 1) // 2
if int(ref_masked.sum()) != expected:
    sys.exit(f"FAIL: causal mask should cover {expected} entries, ref has {int(ref_masked.sum())}")

finite = ~ref_masked
r, o = ref[finite], out[finite]
abs_err = np.abs(r - o)
budget = ATOL + RTOL * np.abs(r)

print(f"  masked entries agree exactly: {int(ref_masked.sum()):,}")
print(f"  finite entries              : {int(finite.sum()):,}")
print(f"  max abs error               : {abs_err.max():.3e}")
print(f"  mean abs error              : {abs_err.mean():.3e}")
print(f"  worst |err| / (atol+rtol|r|): {(abs_err / budget).max():.3f}  (must be < 1)")

# bf16 keeps 8 mantissa bits, so a HEAD_DIM-term dot of unit-normal values carries
# an input-rounding error of order sqrt(HEAD_DIM) * 2^-9 * scale. Anything much
# larger means the kernel is wrong, not that bf16 is imprecise.
predicted = np.sqrt(HEAD_DIM) * 2 ** -9 * np.abs(r).std()
print(f"  predicted bf16 rounding scale: {predicted:.3e}")

if not np.allclose(o, r, rtol=RTOL, atol=ATOL):
    sys.exit("FAIL: exceeds the frontier tolerance floor (rtol 5e-3 / atol 5e-2)")
print("attention_scores_mma matches attention_scores_f32_tiled within bf16 tolerance.")
