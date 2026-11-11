"""Prepare and check BF16 attention scores with exact causal masking."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path("tests/golden")
ROWS, HEADS, HEAD_DIM = 256, 4, 128
RTOL, ATOL = 5e-3, 5e-2


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260710)
    for name in ("Q", "K"):
        values = rng.standard_normal((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
        (root / f"attn_mma_{name}.bin").write_bytes(values.tobytes())
    scale = np.float32(1 / np.sqrt(HEAD_DIM))
    print(f"attention scores fixture: rows={ROWS} heads={HEADS} head_dim={HEAD_DIM}")
    print(f"scale 1/sqrt({HEAD_DIM}) = {scale:.8f} -> 0x{scale.view(np.uint32):08X}")


def load(root, name):
    path = Path(root) / f"attn_mma_{name}.bin"
    if path.stat().st_size != HEADS * ROWS * ROWS * 4:
        raise ValueError(f"{path}: expected {HEADS * ROWS * ROWS} float32 scores")
    return np.fromfile(path, dtype=np.float32).reshape(HEADS, ROWS, ROWS)


def check(root=ROOT):
    ref, out = load(root, "ref"), load(root, "out")
    expected_mask = np.broadcast_to(np.triu(np.ones((ROWS, ROWS), dtype=bool), 1), ref.shape)
    for label, values in (("reference", ref), ("MMA", out)):
        observed_mask = np.isneginf(values)
        if not np.array_equal(observed_mask, expected_mask):
            count = int((observed_mask != expected_mask).sum())
            raise ValueError(f"{label}: causal mask differs at {count} entries")
        if not np.isfinite(values[~expected_mask]).all():
            raise ValueError(f"{label}: nonfinite unmasked scores")

    r, o = ref[~expected_mask], out[~expected_mask]
    abs_error = np.abs(r - o)
    budget = ATOL + RTOL * np.abs(r)
    print(f"  masked entries agree exactly: {int(expected_mask.sum()):,}")
    print(f"  finite entries              : {r.size:,}")
    print(f"  max abs error               : {abs_error.max():.3e}")
    print(f"  mean abs error              : {abs_error.mean():.3e}")
    print(f"  worst |err| / (atol+rtol|r|): {(abs_error / budget).max():.3f}  (must be <= 1)")
    predicted = np.sqrt(HEAD_DIM) * 2 ** -9 * np.abs(r).std()
    print(f"  predicted BF16 rounding scale: {predicted:.3e}")
    if not np.allclose(o, r, rtol=RTOL, atol=ATOL):
        raise ValueError("exceeds attention score tolerance (rtol 5e-3 / atol 5e-2)")
    print("attention_scores_mma matches attention_scores_f32_tiled within BF16 tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    args = parser.parse_args()
    try:
        {"prepare": prepare, "check": check}[args.command]()
    except (OSError, ValueError) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
