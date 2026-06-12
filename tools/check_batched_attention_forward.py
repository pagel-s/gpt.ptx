from pathlib import Path

import numpy as np


ROOT = Path("tests/batched_attention_forward")
THRESHOLD = 5e-4


def read(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def check(name, ref_name, got_name, threshold=THRESHOLD):
    ref = read(ref_name)
    got = read(got_name)
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    finite = np.isfinite(ref)
    max_abs = float(np.max(np.abs(ref[finite] - got[finite]))) if finite.any() else 0.0
    if np.any(~finite):
        if not np.array_equal(np.isneginf(ref), np.isneginf(got)):
            raise SystemExit(f"{name}: -inf mask mismatch")
    status = "PASS" if max_abs <= threshold else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={threshold:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    meta = np.fromfile(ROOT / "meta_i32.bin", dtype=np.int32)
    expected = np.array([2, 3, 2, 4], dtype=np.int32)
    if not np.array_equal(meta, expected):
        raise SystemExit(f"meta mismatch ref={expected.tolist()} got={meta.tolist()}")

    check("q", "q_ref.bin", "q_gpu.bin")
    check("k", "k_ref.bin", "k_gpu.bin")
    check("v", "v_ref.bin", "v_gpu.bin")
    check("scores", "scores_ref.bin", "scores_gpu.bin")
    check("masked", "masked_ref.bin", "masked_gpu.bin")
    check("probs", "probs_ref.bin", "probs_gpu.bin")
    check("attn", "attn_ref.bin", "attn_gpu.bin")
    check("out", "out_ref.bin", "out_gpu.bin")
    print("Batched attention forward GPU test passed.")


if __name__ == "__main__":
    main()
