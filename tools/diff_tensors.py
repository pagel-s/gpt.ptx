import sys
from pathlib import Path
import numpy as np

if len(sys.argv) not in (3, 4):
    print(f"Usage: {sys.argv[0]} <golden.bin> <actual.bin> [max_abs_threshold]")
    sys.exit(1)

golden_file = sys.argv[1]
actual_file = sys.argv[2]
threshold = float(sys.argv[3]) if len(sys.argv) == 4 else 1e-4
if not np.isfinite(threshold) or threshold < 0:
    raise SystemExit("threshold must be finite and nonnegative")

try:
    for filename in (golden_file, actual_file):
        size = Path(filename).stat().st_size
        if size == 0 or size % 4:
            raise ValueError(f"expected nonempty complete float32 data: {filename}")
    golden = np.fromfile(golden_file, dtype=np.float32)
    actual = np.fromfile(actual_file, dtype=np.float32)
except Exception as e:
    print(f"Error reading files: {e}")
    sys.exit(1)

if golden.shape != actual.shape:
    print(f"Shape mismatch: golden {golden.shape} vs actual {actual.shape}")
    sys.exit(1)

# A NaN is never verification evidence, including when both files contain NaN.
if np.isnan(golden).any() or np.isnan(actual).any():
    raise SystemExit("FAIL: NaN in reference or actual tensor")

abs_err = np.zeros_like(golden)
rel_err = np.zeros_like(golden)

# Valid finite values
valid_mask = np.isfinite(golden) & np.isfinite(actual)
abs_err[valid_mask] = np.abs(golden[valid_mask] - actual[valid_mask])
rel_err[valid_mask] = abs_err[valid_mask] / (np.abs(golden[valid_mask]) + 1e-9)

# Invalid: one is inf, other is finite
inf_mismatch = np.isinf(golden) ^ np.isinf(actual)
abs_err[inf_mismatch] = np.inf

# Invalid: different signs of inf
inf_sign_mismatch = np.isinf(golden) & np.isinf(actual) & (np.sign(golden) != np.sign(actual))
abs_err[inf_sign_mismatch] = np.inf

max_abs = np.max(abs_err)
max_rel = np.max(rel_err)

print(f"Max Abs Error: {max_abs:.6e}")
print(f"Max Rel Error: {max_rel:.6e}")

if max_abs > threshold:
    print(f"FAIL: Error exceeds threshold {threshold:.6e}!")
    sys.exit(1)
else:
    print("PASS")
    sys.exit(0)
